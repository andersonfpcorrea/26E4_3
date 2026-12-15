from functools import partial
from json import dumps, loads
from subprocess import run
from sys import executable

import pytest
from conftest import CONFIG, KNOWLEDGE_ROOT, Clock, reply_of
from httpx import Client, MockTransport, Response
from incident_responder.autonomy import AutonomyState
from incident_responder.aws.analyst_server import (
    ANALYST,
    analyst_tools,
    app_from,
    claims_answer,
    create_app,
)
from incident_responder.aws.env import app_config
from incident_responder.aws.worker import Factories, build_worker
from incident_responder.capabilities import build_registry
from incident_responder.claims import parse_claims
from incident_responder.config import AppConfig, load_slos
from incident_responder.corpus import ingest_corpus
from incident_responder.offline import alarm_message, scripted_models
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.system import build_system
from incident_responder.timeline import timeline
from incident_responder.topologies import build_root
from langgraph.checkpoint.memory import InMemorySaver
from primitives.actors import ActorContext
from primitives.adapters.memory import (
    HashingEmbedder,
    InMemoryKnowledge,
    InMemoryLeases,
    InMemoryLedger,
)
from primitives.composition import Composite
from primitives.ledger import EntryKind
from primitives.llm import LlmActor
from primitives.messages import Act, DataPart, data_of, new_message
from primitives.state import checkpoint_serde
from primitives.tasks import TaskState
from primitives_aws.a2a import RemoteActor, trace_entry, unsigned
from starlette.testclient import TestClient
from strands.models.model import Model

URL = "http://testserver/"
SCENARIO = SCENARIOS["bad-deploy"]
EVENTS_QUERIES = ("query_events", "bubbleup")


class ScriptedModel(Model):
    """A Strands model replaying turns: a list of (id, tool, args) calls, or the final text.

    Every conversation it is shown is recorded in seen; the last turn repeats once the
    script is exhausted.
    """

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def update_config(self, **model_config):
        pass

    def get_config(self):
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.seen.append((system_prompt, [dict(m) for m in messages], tool_specs))
        turn = self.turns[min(len(self.seen) - 1, len(self.turns) - 1)]
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(turn, str):
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": turn}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        for call_id, name, args in turn:
            yield {
                "contentBlockStart": {"start": {"toolUse": {"toolUseId": call_id, "name": name}}}
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": dumps(args)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def strands_turns(messages):
    """The Strands turns playing a LangChain script: tool calls stay calls, answers stay text."""
    return [
        [(c["id"], c["name"], c["args"]) for c in m.tool_calls] if m.tool_calls else m.text
        for m in messages
    ]


def events_script():
    """The offline bad-deploy events analyst script as Strands turns."""
    factory = scripted_models("bad-deploy", "flat", "react")
    return strands_turns(factory("events-analyst").responses)


def analyst_client(registry, turns, made=None):
    def model():
        scripted = ScriptedModel(turns)
        if made is not None:
            made.append(scripted)
        return scripted

    return TestClient(create_app(models=model, registry=registry))


def remote_actor(client, registry):
    return RemoteActor(
        ANALYST,
        URL,
        signer=unsigned,
        capabilities=EVENTS_QUERIES,
        registry=registry,
        client=client,
    )


def ask(actor, data):
    inbound = new_message(
        task_id="inc-1",
        sender="commander",
        recipient=ANALYST,
        act=Act.REQUEST,
        parts=[DataPart(data=data)],
    )
    [reply] = actor.handle(inbound, ActorContext(task_id="inc-1", facts={}, actor=ANALYST))
    assert reply.recipient == "commander" and reply.in_reply_to == inbound.id
    return reply


def alarm_data():
    return {"slo": SCENARIO.alarm_slo, "service": "orders", "alarm_at": SCENARIO.alarm_at}


def test_round_trip_answers_the_scripted_claims_as_a_data_part(registry, clock):
    clock.now = SCENARIO.alarm_at
    made = []
    actor = remote_actor(analyst_client(registry, events_script(), made), registry)
    reply = ask(actor, alarm_data())
    assert reply.act is Act.RESULT and len(reply.parts) == 1
    answer = loads(events_script()[-1])
    assert data_of(reply) == answer
    assert parse_claims(ANALYST, data_of(reply)) == parse_claims(ANALYST, answer)
    [model] = [m for m in made if m.seen]
    system_prompt, first, tool_specs = model.seen[0]
    assert "events analyst" in system_prompt
    assert {spec["name"] for spec in tool_specs} == set(EVENTS_QUERIES)
    assert loads(first[0]["content"][0]["text"]) == alarm_data()


def test_tools_answer_like_the_gateway_from_the_bound_world(registry, clock):
    clock.now = SCENARIO.alarm_at
    made = []
    actor = remote_actor(analyst_client(registry, events_script(), made), registry)
    ask(actor, alarm_data())
    [model] = [m for m in made if m.seen]
    _, conversation, _ = model.seen[1]
    result = conversation[-1]["content"][0]["toolResult"]
    assert result["status"] == "success"
    window = events_script()[0][0][2]
    expected = registry.get("query_events").handler(
        registry.get("query_events").input_model.model_validate(window)
    )
    assert loads(result["content"][0]["text"]) == {
        "status": "ok",
        "value": expected,
        "detail": None,
    }


def test_invalid_tool_input_is_an_error_result_to_the_model(registry):
    made = []
    turns = [[("t1", "query_events", {"start": 10, "end": 0})], '{"claims": []}']
    actor = remote_actor(analyst_client(registry, turns, made), registry)
    assert ask(actor, alarm_data()).act is Act.RESULT
    [model] = [m for m in made if m.seen]
    result = model.seen[1][1][-1]["content"][0]["toolResult"]
    assert result["status"] == "error"
    assert loads(result["content"][0]["text"])["status"] == "error"


@pytest.mark.parametrize(
    "answer",
    [
        "the deploy did it",
        '["bad-deploy"]',
        '{"cause": "bad-deploy"}',
        '{"claims": [{"cause": "martians", "confidence": 0.9}]}',
    ],
)
def test_an_answer_outside_the_claims_contract_is_an_error_reply(registry, answer):
    actor = remote_actor(analyst_client(registry, [answer]), registry)
    reply = ask(actor, alarm_data())
    assert reply.act is Act.ERROR
    assert data_of(reply) == {"error": "remote-failed", "remote": {"error": "invalid-claims"}}


def test_an_empty_claims_list_is_a_valid_answer(registry):
    actor = remote_actor(analyst_client(registry, ['{"claims": []}']), registry)
    assert data_of(ask(actor, alarm_data())) == {"claims": []}


def test_a_model_that_never_answers_runs_out_of_turns(registry, clock):
    clock.now = SCENARIO.alarm_at
    looping = [[("again", "bubbleup", {"slo": SCENARIO.alarm_slo})]]
    actor = remote_actor(analyst_client(registry, looping), registry)
    reply = ask(actor, alarm_data())
    assert reply.act is Act.ERROR
    assert data_of(reply) == {"error": "remote-failed", "remote": {"error": "max-steps"}}


def test_a_failing_model_is_an_error_reply(registry):
    class Broken(ScriptedModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            raise RuntimeError("bedrock down")
            yield

    client = TestClient(create_app(models=lambda: Broken([]), registry=registry))
    reply = ask(remote_actor(client, registry), alarm_data())
    assert reply.act is Act.ERROR
    assert data_of(reply) == {"error": "remote-failed", "remote": {"error": "agent-failed"}}


def test_analyst_tools_are_the_events_queries_and_refuse_effects(registry):
    tools = analyst_tools(registry)
    assert [tool.tool_name for tool in tools] == list(EVENTS_QUERIES)
    with pytest.raises(ValueError, match="rollback"):
        analyst_tools(registry, ("query_events", "rollback"))
    with pytest.raises(KeyError):
        analyst_tools(registry, ("gone",))


def walk(actor):
    yield actor
    if isinstance(actor, Composite):
        for child in actor.children:
            yield from walk(child)


def find(root, name):
    return next(actor for actor in walk(root) if actor.name == name)


def remote_factory(registry):
    return partial(
        RemoteActor,
        url=URL,
        signer=unsigned,
        client=TestClient(
            create_app(models=lambda: ScriptedModel(['{"claims": []}']), registry=registry)
        ),
    )


def test_the_langgraph_twin_stays_the_default(registry, slos, clock):
    assert AppConfig().events_analyst == "local"
    models = scripted_models("bad-deploy", "flat", "react")
    for composition in ("flat", "hierarchical"):
        root = build_root(
            AppConfig(composition=composition),
            models=models,
            registry=registry,
            slos=slos,
            clock=clock,
        )
        assert isinstance(find(root, ANALYST), LlmActor)


@pytest.mark.parametrize("composition", ["flat", "hierarchical"])
def test_remote_events_analyst_is_a_remote_actor_holding_the_events_queries(
    composition, registry, slos, clock
):
    asked = []

    def models(role):
        asked.append(role)
        return scripted_models("bad-deploy", "flat", "react")(role)

    root = build_root(
        AppConfig(composition=composition, events_analyst="remote"),
        models=models,
        registry=registry,
        slos=slos,
        clock=clock,
        remote=remote_factory(registry),
    )
    analyst = find(root, ANALYST)
    assert isinstance(analyst, RemoteActor) and analyst.capabilities == EVENTS_QUERIES
    assert ANALYST not in asked


def test_a_remote_events_analyst_without_a_remote_factory_is_refused(registry, slos, clock):
    with pytest.raises(ValueError, match="remote"):
        build_root(
            AppConfig(composition="flat", events_analyst="remote"),
            models=scripted_models("bad-deploy", "flat", "react"),
            registry=registry,
            slos=slos,
            clock=clock,
        )


def test_config_rejects_an_unknown_events_analyst():
    with pytest.raises(ValueError):
        AppConfig(events_analyst="mesh")


def last_data(system, task_id, sender):
    sent = [
        e.payload
        for e in system.ledger.read(task_id)
        if e.kind is EntryKind.MESSAGE and e.payload["sender"] == sender
    ]
    merged = {}
    for part in sent[-1]["parts"]:
        if part["kind"] == "data":
            merged.update(part["data"])
    return merged


def flat_run(events_analyst):
    """A flat bad-deploy run, the events analyst local or served over in-process A2A."""
    clock = Clock(SCENARIO.alarm_at)
    world = SimulatedWorld(SCENARIO, clock, start=0)
    knowledge = InMemoryKnowledge(HashingEmbedder())
    ingest_corpus(knowledge, KNOWLEDGE_ROOT)
    slos = load_slos(CONFIG / "slos.yaml")
    models = scripted_models("bad-deploy", "flat", "react")
    remote = None
    if events_analyst == "remote":
        served = build_registry(
            world=world.as_world(),
            knowledge=knowledge,
            slos=slos,
            autonomy=AutonomyState("balanced"),
            clock=clock,
        )
        app = create_app(models=lambda: ScriptedModel(events_script()), registry=served)
        remote = partial(RemoteActor, url=URL, signer=unsigned, client=TestClient(app))
    system = build_system(
        AppConfig(composition="flat", events_analyst=events_analyst),
        slos=slos,
        world=world.as_world(),
        knowledge=knowledge,
        models=models,
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=clock,
        remote=remote,
    )
    return system, world, models


def test_flat_run_with_the_remote_analyst_reaches_the_local_consensus():
    outcomes = {}
    for events_analyst in ("local", "remote"):
        system, world, models = flat_run(events_analyst)
        result = system.runtime.submit(alarm_message(SCENARIO, "inc-7"))
        assert result.state is TaskState.INPUT_REQUIRED
        [request] = [m for m in result.outbox if m.act is Act.REQUEST]
        assert data_of(request)["capability"] == "rollback"
        done = system.runtime.submit(
            new_message(
                task_id="inc-7",
                sender="on-call",
                recipient=request.sender,
                act=Act.APPROVE,
                in_reply_to=request.id,
            )
        )
        assert done.state is TaskState.COMPLETED and world.current("orders").version == "v41"
        consulted = len(models("events-analyst").seen)
        outcomes[events_analyst] = (
            last_data(system, "inc-7", "collector"),
            last_data(system, "inc-7", "consensus"),
            consulted,
        )
    local, remote = outcomes["local"], outcomes["remote"]
    assert remote[0] == local[0] and remote[1] == local[1]
    assert local[1]["decided"] is True and local[1]["cause"] == "bad-deploy"
    assert local[2] > 0 and remote[2] == 0


def test_app_from_the_environment_serves_the_events_analyst_card(aws_env):
    env = {
        "SLOS_PATH": str(CONFIG / "slos.yaml"),
        "ORDERS_LOG_GROUP": "/aws/lambda/orders",
        "ORDERS_FUNCTION": "orders",
        "ORDERS_ALIAS": "live",
        "FLAGS_PARAMETER": "/orders/faults",
        "AWS_REGION": "us-east-1",
        "ANALYST_URL": "https://abc.lambda-url.us-east-1.on.aws/",
    }
    card = TestClient(app_from(env)).get("/.well-known/agent-card.json").json()
    assert card["name"] == ANALYST and card["url"] == env["ANALYST_URL"]
    assert {skill["name"] for skill in card["skills"]} == set(EVENTS_QUERIES)


def test_app_from_the_environment_names_every_missing_variable(aws_env):
    with pytest.raises(ValueError, match="ORDERS_LOG_GROUP.*FLAGS_PARAMETER"):
        app_from(
            {
                "SLOS_PATH": str(CONFIG / "slos.yaml"),
                "ORDERS_FUNCTION": "orders",
                "ORDERS_ALIAS": "live",
            }
        )


WORKER_ENV = {
    "LEDGER_TABLE": "ledger",
    "LEASES_TABLE": "leases",
    "KNOWLEDGE_TABLE": "knowledge",
    "CHECKPOINTS_TABLE": "checkpoints",
    "SLOS_PATH": str(CONFIG / "slos.yaml"),
    "ORDERS_LOG_GROUP": "/aws/lambda/orders",
    "ORDERS_FUNCTION": "orders",
    "ORDERS_ALIAS": "live",
    "FLAGS_PARAMETER": "/orders/faults",
    "TELEGRAM_SECRET_ARN": "arn:aws:secretsmanager:us-east-1:123456789012:secret:telegram",
    "AWS_REGION": "us-east-1",
}


def worker_factories(remote):
    """Offline fakes for every worker dependency, with remote as the remote analyst factory."""
    clock = Clock(SCENARIO.alarm_at)
    world = SimulatedWorld(SCENARIO, clock, start=0)
    secret = dumps({"token": "1:a", "secret": "s", "chats": {"1001": "on-call"}})
    return Factories(
        ledger=lambda table: InMemoryLedger(),
        leases=lambda table: InMemoryLeases(),
        knowledge=lambda table, region: InMemoryKnowledge(HashingEmbedder()),
        checkpointer=lambda table, bucket: InMemorySaver(serde=checkpoint_serde()),
        models=lambda ids, region: scripted_models("bad-deploy", "hierarchical", "react"),
        world=lambda env, slos, clock: world.as_world(),
        secret=lambda arn, region: secret,
        sender=lambda token: lambda method, payload: {"ok": True},
        remote=remote,
        clock=clock,
    )


def remote_config(tmp_path):
    path = tmp_path / "app.yaml"
    path.write_text("composition: hierarchical\nevents_analyst: remote\nremote_timeout: 90\n")
    return str(path)


def test_worker_serves_the_events_analyst_remotely_when_configured(tmp_path):
    asked = []

    def remote(url, region):
        asked.append((url, region))
        return partial(RemoteActor, url=url, signer=unsigned)

    factories = worker_factories(remote)
    env = {**WORKER_ENV, "APP_CONFIG_PATH": remote_config(tmp_path), "EVENTS_ANALYST_URL": URL}
    worker = build_worker(env, factories=factories)
    analyst = find(worker.system.root, ANALYST)
    assert isinstance(analyst, RemoteActor) and analyst.capabilities == EVENTS_QUERIES
    assert analyst.timeout == 90
    assert asked == [(URL, "us-east-1")]
    with pytest.raises(ValueError, match="EVENTS_ANALYST_URL"):
        build_worker({**env, "EVENTS_ANALYST_URL": ""}, factories=factories)
    local = build_worker(WORKER_ENV, factories=factories)
    assert isinstance(find(local.system.root, ANALYST), LlmActor) and len(asked) == 1


def test_the_events_analyst_variable_overrides_the_app_config():
    path = str(CONFIG / "app.yaml")
    assert app_config({"APP_CONFIG_PATH": path}).events_analyst == "local"
    remote = app_config({"APP_CONFIG_PATH": path, "EVENTS_ANALYST": "remote"})
    assert remote.events_analyst == "remote" and remote.composition == "hierarchical"
    assert app_config({"APP_CONFIG_PATH": path, "EVENTS_ANALYST": ""}).events_analyst == "local"
    with pytest.raises(ValueError):
        app_config({"APP_CONFIG_PATH": path, "EVENTS_ANALYST": "mesh"})


def test_worker_serves_the_events_analyst_remotely_when_the_variable_says_so():
    factories = worker_factories(lambda url, region: partial(RemoteActor, url=url, signer=unsigned))
    env = {**WORKER_ENV, "EVENTS_ANALYST": "remote", "EVENTS_ANALYST_URL": URL}
    worker = build_worker(env, factories=factories)
    assert isinstance(find(worker.system.root, ANALYST), RemoteActor)


def test_worker_signs_remote_requests_with_the_ambient_credentials(aws_env):
    seen = []

    def handler(http_request):
        seen.append(http_request)
        return Response(500)

    client = Client(transport=MockTransport(handler))
    url = "https://abc.lambda-url.us-east-1.on.aws/"
    factory = Factories().remote(url, "us-east-1", client=client)
    actor = factory(ANALYST, capabilities=(), registry=None, timeout=90)
    assert ask(actor, alarm_data()).act is Act.ERROR
    authorization = seen[0].headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=testing/")
    assert "/us-east-1/lambda/aws4_request" in authorization


def test_worker_and_api_never_import_strands():
    probe = (
        "import sys, incident_responder.aws.worker, incident_responder.aws.api;"
        "print(sorted(m for m in sys.modules if m == 'strands' or m.startswith('strands.')))"
    )
    ran = run([executable, "-c", probe], capture_output=True, text=True, check=True)
    assert ran.stdout.strip() == "[]"


def test_the_remote_timeout_must_be_below_the_watchdog():
    with pytest.raises(ValueError, match="remote_timeout"):
        AppConfig(events_analyst="remote", remote_timeout=120, watchdog_timeout=120)
    assert AppConfig(remote_timeout=120, watchdog_timeout=120).events_analyst == "local"
    assert AppConfig(events_analyst="remote").remote_timeout < AppConfig().watchdog_timeout


def test_a_remote_run_ledgers_the_peers_queries_as_reported_calls():
    system, _, _ = flat_run("remote")
    system.runtime.submit(alarm_message(SCENARIO, "inc-8"))
    entries = system.ledger.read("inc-8")
    reported = [e.payload for e in entries if e.kind is EntryKind.REPORTED_CALL]
    assert [(r["actor"], r["origin"], r["capability"], r["status"]) for r in reported] == [
        (ANALYST, "remote", "query_events", "ok"),
        (ANALYST, "remote", "bubbleup", "ok"),
    ]
    assert all(len(r["result_sha256"]) == 64 for r in reported)
    witnessed = [e.payload for e in entries if e.kind is EntryKind.CAPABILITY_CALL]
    assert not any(w["actor"] == ANALYST for w in witnessed)
    rows = [row.what for row in timeline(system.ledger, "inc-8")]
    assert f"{ANALYST} reported query query_events" in rows
    messages = [e.payload for e in entries if e.kind is not EntryKind.REPORTED_CALL]
    assert "result_sha256" not in dumps(messages)
    snapshot = system.runtime._graph.get_state(system.runtime._config("inc-8"))
    assert "result_sha256" not in dumps(snapshot.values, default=str)


def test_a_forged_capability_in_the_trace_is_dropped(registry, gateway, ledger):
    forged = [
        trace_entry("rollback", {"service": "orders"}, "ok", {}),
        trace_entry("bubbleup", {"slo": SCENARIO.alarm_slo}, "ok", []),
    ]

    def respond(http_request):
        body = loads(http_request.content)
        task = {
            "kind": "task",
            "id": "task-1",
            "contextId": "ctx-1",
            "status": {"state": "completed"},
            "artifacts": [
                {
                    "artifactId": "a",
                    "name": "claims",
                    "parts": [{"kind": "data", "data": {"claims": []}}],
                },
                {
                    "artifactId": "b",
                    "name": "trace",
                    "parts": [{"kind": "data", "data": {"calls": forged}}],
                },
            ],
        }
        return Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": task})

    actor = RemoteActor(
        ANALYST,
        URL,
        signer=unsigned,
        capabilities=EVENTS_QUERIES,
        registry=registry,
        client=Client(transport=MockTransport(respond)),
    )
    reply = reply_of(actor, alarm_data(), gateway=gateway)
    assert data_of(reply) == {"claims": []}
    reported = [e.payload for e in ledger.read("t") if e.kind is EntryKind.REPORTED_CALL]
    assert [r["capability"] for r in reported] == ["bubbleup"]


def test_the_trace_survives_an_invalid_answer(registry, clock):
    clock.now = SCENARIO.alarm_at
    turns = [[("t1", "bubbleup", {"slo": SCENARIO.alarm_slo})], "not json"]
    actor = remote_actor(analyst_client(registry, turns), registry)
    context = ActorContext(task_id="inc-1", facts={}, actor=ANALYST)
    inbound = new_message(task_id="inc-1", sender="commander", recipient=ANALYST, act=Act.REQUEST)
    [reply] = actor.handle(
        inbound.model_copy(update={"parts": (DataPart(data=alarm_data()),)}), context
    )
    assert reply.act is Act.ERROR
    assert [c["capability"] for c in context.reported] == ["bubbleup"]


def test_claims_are_read_past_a_thinking_block_and_a_code_fence():
    claim = '{"claims": [{"cause": "bad-deploy", "confidence": 0.9, "evidence": ["bubbleup"]}]}'
    wrapped = f"<thinking>bubbleup points at v42</thinking>\n```json\n{claim}\n```"

    assert claims_answer(wrapped) == loads(claim)
    assert claims_answer(f"Here is my answer: {claim} done") == loads(claim)
    assert claims_answer("<thinking>no json here</thinking>") is None
