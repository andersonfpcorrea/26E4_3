from contextlib import contextmanager
from json import dumps
from logging import WARNING
from os import environ
from types import SimpleNamespace

import pytest
from conftest import CONFIG, KNOWLEDGE_ROOT, Clock
from fastapi.testclient import TestClient
from incident_responder import tracing
from incident_responder.aws.api import create_app
from incident_responder.aws.worker import Factories, build_worker
from incident_responder.config import AppConfig, load_slos
from incident_responder.corpus import ingest_corpus
from incident_responder.offline import alarm_message, scripted_models
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.system import build_system
from incident_responder.timeline import timeline
from incident_responder.tracing import (
    configure_tracing,
    langsmith_trace_id,
    trace_url,
    traced_run,
    tracing_enabled,
)
from langgraph.checkpoint.memory import InMemorySaver
from langsmith.run_helpers import trace, tracing_context
from primitives.adapters.memory import (
    HashingEmbedder,
    InMemoryKnowledge,
    InMemoryLeases,
    InMemoryLedger,
)
from primitives.state import checkpoint_serde

SCENARIO = SCENARIOS["bad-deploy"]
KEY = "lsv2_pt_super_secret_value"
LS_ARN = "arn:aws:secretsmanager:us-east-1:123456789012:secret:langsmith"
TG_ARN = "arn:aws:secretsmanager:us-east-1:123456789012:secret:telegram"
CALLER = {"authorizer": {"iam": {"userArn": "arn:aws:iam::1:user/oncall"}}}
ENV = {
    "LEDGER_TABLE": "ledger",
    "LEASES_TABLE": "leases",
    "KNOWLEDGE_TABLE": "knowledge",
    "CHECKPOINTS_TABLE": "checkpoints",
    "SLOS_PATH": str(CONFIG / "slos.yaml"),
    "APP_CONFIG_PATH": str(CONFIG / "app.yaml"),
    "ORDERS_LOG_GROUP": "/aws/lambda/orders",
    "ORDERS_FUNCTION": "orders",
    "ORDERS_ALIAS": "live",
    "FLAGS_PARAMETER": "/orders/faults",
    "TELEGRAM_SECRET_ARN": TG_ARN,
    "LANGSMITH_SECRET_ARN": LS_ARN,
    "AWS_REGION": "us-east-1",
}


class Deployment:
    def __init__(self, langsmith_secret=KEY):
        self.clock = Clock(SCENARIO.alarm_at)
        self.ledger = InMemoryLedger()
        self.knowledge = InMemoryKnowledge(HashingEmbedder())
        ingest_corpus(self.knowledge, KNOWLEDGE_ROOT)
        self.world = SimulatedWorld(SCENARIO, self.clock, start=0)
        self.langsmith_secret = langsmith_secret
        self.secret_reads = []

    def secret(self, arn, region):
        self.secret_reads.append(arn)
        if arn == LS_ARN:
            return self.langsmith_secret
        return dumps({"token": "123456:ABC-def", "secret": "s3cret", "chats": {"1001": "on-call"}})

    def worker(self, env):
        self.tracing_env = {}
        self.flushes = []
        leases = InMemoryLeases()
        checkpointer = InMemorySaver(serde=checkpoint_serde())
        return build_worker(
            env,
            factories=Factories(
                ledger=lambda table: self.ledger,
                leases=lambda table: leases,
                knowledge=lambda table, region: self.knowledge,
                checkpointer=lambda table, bucket: checkpointer,
                models=lambda ids, region: scripted_models("bad-deploy", "hierarchical", "react"),
                world=lambda env, slos, clock: self.world.as_world(),
                secret=self.secret,
                sender=lambda token: lambda method, payload: {"ok": True},
                clock=self.clock,
                tracing_env=self.tracing_env,
                flush=lambda: self.flushes.append(1),
            ),
        )


@pytest.fixture
def clean_langsmith_env(monkeypatch):
    for name in ("LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


@pytest.fixture
def fake_langsmith(monkeypatch):
    """Replace LangSmith's run helpers with recorders and a fixed current trace id."""
    entered = []

    @contextmanager
    def fake_trace(name, run_type="chain", **kwargs):
        entered.append(("trace", name, kwargs.get("metadata")))
        yield

    @contextmanager
    def fake_context(**kwargs):
        entered.append(("context", kwargs))
        yield

    monkeypatch.setattr(tracing, "trace", fake_trace)
    monkeypatch.setattr(tracing, "tracing_context", fake_context)
    monkeypatch.setattr(tracing, "get_current_run_tree", lambda: SimpleNamespace(trace_id="tr-1"))
    return entered


def _knowledge():
    knowledge = InMemoryKnowledge(HashingEmbedder())
    ingest_corpus(knowledge, KNOWLEDGE_ROOT)
    return knowledge


def alarm():
    return alarm_message(SCENARIO, "inc-1")


def test_tracing_is_enabled_only_by_an_explicit_true():
    assert tracing_enabled({"LANGSMITH_TRACING": "true"})
    assert tracing_enabled({"LANGSMITH_TRACING": " TRUE "})
    assert not tracing_enabled({"LANGSMITH_TRACING": "false"})
    assert not tracing_enabled({"LANGSMITH_TRACING": "1"})
    assert not tracing_enabled({})


def test_no_trace_id_outside_a_langsmith_run():
    assert langsmith_trace_id() is None


def test_trace_id_is_the_root_trace_of_the_current_run_tree():
    with tracing_context(enabled="local"), trace("outer") as outer:
        with trace("inner"):
            assert langsmith_trace_id() == str(outer.trace_id)
    assert langsmith_trace_id() is None


def test_link_is_built_from_project_and_trace_alone(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    monkeypatch.delenv("LANGSMITH_API_KEY")
    assert trace_url("26E4_3", "abc-123") == (
        "https://smith.langchain.com/projects/p/26E4_3/r/abc-123"
    )
    assert trace_url("my proj", "a/b", base="https://eu.smith.langchain.com/") == (
        "https://eu.smith.langchain.com/projects/p/my%20proj/r/a%2Fb"
    )
    assert "LANGSMITH_API_KEY" not in environ


def test_link_uses_the_deployed_project_url_when_one_is_given():
    url = "https://smith.langchain.com/o/org-1/projects/p/proj-1/"
    assert trace_url("26E4_3", "a/b", project_url=url) == (
        "https://smith.langchain.com/o/org-1/projects/p/proj-1/r/a%2Fb"
    )


def test_configure_tracing_reads_nothing_while_disabled():
    reads = []
    target = {}
    assert not configure_tracing(
        {"LANGSMITH_SECRET_ARN": LS_ARN},
        lambda arn, region: reads.append(arn) or KEY,
        "us-east-1",
        target=target,
    )
    assert reads == []
    assert target == {}


def test_configure_tracing_sets_the_key_without_logging_it(caplog):
    target = {}
    env = {"LANGSMITH_TRACING": "true", "LANGSMITH_SECRET_ARN": LS_ARN}
    with caplog.at_level(0):
        assert configure_tracing(env, lambda arn, region: f"{KEY}\n", "us-east-1", target=target)
    assert target == {"LANGSMITH_API_KEY": KEY, "LANGCHAIN_CALLBACKS_BACKGROUND": "false"}
    assert KEY not in caplog.text


@pytest.mark.parametrize("raw", ["unset", "   ", ""])
def test_configure_tracing_stays_off_on_the_placeholder(raw, caplog):
    target = {}
    env = {"LANGSMITH_TRACING": "true", "LANGSMITH_SECRET_ARN": LS_ARN}
    with caplog.at_level(WARNING):
        assert not configure_tracing(env, lambda arn, region: raw, "us-east-1", target=target)
    assert target == {"LANGSMITH_TRACING": "false"}
    assert "no key" in caplog.text


def test_configure_tracing_survives_an_unreadable_secret_without_leaking_its_error(caplog):
    def boom(arn, region):
        raise RuntimeError(f"denied for {KEY}")

    env = {"LANGSMITH_TRACING": "true", "LANGSMITH_SECRET_ARN": LS_ARN}
    with caplog.at_level(0):
        assert not configure_tracing(env, boom, "us-east-1", target={})
    assert KEY not in caplog.text
    assert "RuntimeError" in caplog.text


def test_configure_tracing_needs_the_secret_arn(caplog):
    with caplog.at_level(WARNING):
        assert not configure_tracing(
            {"LANGSMITH_TRACING": "true"}, lambda a, r: KEY, "us-east-1", target={}
        )
    assert "LANGSMITH_SECRET_ARN" in caplog.text


@pytest.mark.parametrize(
    ("env", "reader"),
    [
        ({"LANGSMITH_TRACING": "true"}, lambda arn, region: KEY),
        ({"LANGSMITH_TRACING": "true", "LANGSMITH_SECRET_ARN": LS_ARN}, lambda a, r: "unset"),
        ({"LANGSMITH_TRACING": "true", "LANGSMITH_SECRET_ARN": LS_ARN}, lambda a, r: 1 / 0),
    ],
)
def test_every_failure_path_forces_the_tracing_flag_off(env, reader):
    target = {"LANGSMITH_TRACING": "true"}
    assert not configure_tracing(env, reader, "us-east-1", target=target)
    assert target == {"LANGSMITH_TRACING": "false"}


def test_setting_the_key_clears_langsmiths_cached_environment(monkeypatch):
    cleared = []
    monkeypatch.setattr(
        tracing, "get_env_var", SimpleNamespace(cache_clear=lambda: cleared.append(1))
    )
    env = {"LANGSMITH_TRACING": "true", "LANGSMITH_SECRET_ARN": LS_ARN}
    assert configure_tracing(env, lambda a, r: KEY, "us-east-1", target={})
    assert cleared == [1]


def test_cache_is_left_alone_when_no_key_was_set(monkeypatch):
    cleared = []
    monkeypatch.setattr(
        tracing, "get_env_var", SimpleNamespace(cache_clear=lambda: cleared.append(1))
    )
    configure_tracing({}, lambda a, r: KEY, "us-east-1", target={})
    assert cleared == []


def test_runtime_stamps_the_id_of_a_real_local_run_tree_inside_the_watchdog_thread():
    ledger = InMemoryLedger()
    system = build_system(
        AppConfig(composition="hierarchical", commander="react"),
        slos=load_slos(CONFIG / "slos.yaml"),
        world=SimulatedWorld(SCENARIO, Clock(SCENARIO.alarm_at), start=0).as_world(),
        knowledge=_knowledge(),
        models=scripted_models("bad-deploy", "hierarchical", "react"),
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=Clock(SCENARIO.alarm_at),
        trace_id=langsmith_trace_id,
    )
    with tracing_context(enabled="local"), trace("incident-run") as run:
        system.runtime.submit(alarm())
    stamped = {entry.trace_id for entry in ledger.read("inc-1")}
    assert stamped == {str(run.trace_id)}


def test_tracing_context_is_not_entered_when_disabled(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("LangSmith touched while tracing is off")

    monkeypatch.setattr(tracing, "trace", explode)
    monkeypatch.setattr(tracing, "tracing_context", explode)
    ran = []
    with traced_run("t1", "hierarchical", enabled=False):
        ran.append(True)
    assert ran == [True]


def test_enabled_run_is_one_trace_carrying_task_and_composition(fake_langsmith):
    with traced_run("t1", "hierarchical", enabled=True):
        pass
    assert ("trace", "incident-run", {"task_id": "t1", "composition": "hierarchical"}) in (
        fake_langsmith
    )
    assert any(item[0] == "context" for item in fake_langsmith)


def test_worker_without_tracing_never_touches_langsmith_and_leaves_entries_unstamped(
    monkeypatch, clean_langsmith_env
):
    def explode(*args, **kwargs):
        raise AssertionError("LangSmith touched while tracing is off")

    monkeypatch.setattr(tracing, "trace", explode)
    monkeypatch.setattr(tracing, "tracing_context", explode)
    deployment = Deployment()
    worker = deployment.worker(ENV)
    worker.submit(alarm())
    entries = deployment.ledger.read("inc-1")
    assert entries
    assert {entry.trace_id for entry in entries} == {None}
    assert deployment.secret_reads == [TG_ARN]
    assert deployment.tracing_env == {}
    assert deployment.flushes == []
    assert "LANGSMITH_API_KEY" not in environ


def test_traced_worker_stamps_every_entry_and_timeline_rows_expose_the_trace(
    monkeypatch, clean_langsmith_env, fake_langsmith, caplog
):
    deployment = Deployment()
    with caplog.at_level(0):
        worker = deployment.worker({**ENV, "LANGSMITH_TRACING": "true"})
        worker.submit(alarm())
    assert deployment.tracing_env == {
        "LANGSMITH_API_KEY": KEY,
        "LANGCHAIN_CALLBACKS_BACKGROUND": "false",
    }
    assert KEY not in caplog.text
    entries = deployment.ledger.read("inc-1")
    assert {entry.trace_id for entry in entries} == {"tr-1"}
    assert {row.trace for row in timeline(deployment.ledger, "inc-1")} == {"tr-1"}
    traces = [item for item in fake_langsmith if item[0] == "trace"]
    assert traces
    assert traces[0][2] == {"task_id": "inc-1", "composition": "hierarchical"}


def test_timeline_response_links_traces_when_a_project_is_configured(
    monkeypatch, clean_langsmith_env, fake_langsmith
):
    import json

    deployment = Deployment()
    worker = deployment.worker({**ENV, "LANGSMITH_TRACING": "true"})
    worker.submit(alarm())
    headers = {"x-amzn-request-context": json.dumps(CALLER)}

    def fetch(project, project_url=None):
        app = create_app(
            lambda: worker,
            approvers={"arn:aws:iam::1:user/oncall": "on-call"},
            trace_project=project,
            trace_project_url=project_url,
        )
        return TestClient(app).get("/incidents/inc-1/timeline", headers=headers).json()

    linked = fetch("26E4_3")
    assert linked["links"] == {"tr-1": "https://smith.langchain.com/projects/p/26E4_3/r/tr-1"}
    assert {row["trace"] for row in linked["rows"]} == {"tr-1"}
    assert fetch(None)["links"] == {}
    url = "https://smith.langchain.com/o/org-1/projects/p/proj-1"
    assert fetch("26E4_3", url)["links"] == {"tr-1": f"{url}/r/tr-1"}
    assert fetch(None, url)["links"] == {"tr-1": f"{url}/r/tr-1"}


def test_an_enabled_run_flushes_after_its_trace_closes_even_when_it_raises(fake_langsmith):
    flushed = []

    def flush():
        flushed.append(len(fake_langsmith))

    with pytest.raises(RuntimeError), traced_run("t1", "hierarchical", enabled=True, flush=flush):
        raise RuntimeError("boom")
    assert flushed == [len(fake_langsmith)]


def test_a_failed_flush_is_logged_and_never_fails_the_run(fake_langsmith, caplog):
    def flush():
        raise ConnectionError(KEY)

    with caplog.at_level(WARNING), traced_run("t1", "hierarchical", enabled=True, flush=flush):
        pass
    assert "ConnectionError" in caplog.text
    assert KEY not in caplog.text


def test_a_disabled_run_never_flushes():
    flushed = []
    with traced_run("t1", "hierarchical", enabled=False, flush=lambda: flushed.append(1)):
        pass
    assert flushed == []


def test_traced_worker_flushes_once_per_traced_submit(clean_langsmith_env, fake_langsmith):
    deployment = Deployment()
    worker = deployment.worker({**ENV, "LANGSMITH_TRACING": "true"})
    worker.submit(alarm())
    assert deployment.flushes == [1]


def test_an_idle_tick_is_not_traced(clean_langsmith_env, fake_langsmith):
    deployment = Deployment()
    worker = deployment.worker({**ENV, "LANGSMITH_TRACING": "true"})
    worker.process({"body": dumps({"kind": "tick"})})
    assert [item for item in fake_langsmith if item[0] == "trace"] == []
    assert deployment.flushes == []


def test_a_tick_over_open_tasks_is_one_trace(clean_langsmith_env, fake_langsmith):
    deployment = Deployment()
    worker = deployment.worker({**ENV, "LANGSMITH_TRACING": "true"})
    worker.submit(alarm())
    fake_langsmith.clear()
    worker.process({"body": dumps({"kind": "tick"})})
    traces = [item for item in fake_langsmith if item[0] == "trace"]
    assert [item[2]["task_id"] for item in traces] == ["tick"]
    assert deployment.flushes == [1, 1]
