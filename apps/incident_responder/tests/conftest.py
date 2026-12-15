from json import dumps
from pathlib import Path

import pytest
from incident_responder.autonomy import AutonomyState
from incident_responder.aws.api import IDENTITY_HEADER
from incident_responder.aws.worker import Factories, build_worker
from incident_responder.capabilities import build_registry
from incident_responder.config import AppConfig, load_slos
from incident_responder.corpus import ingest_corpus
from incident_responder.offline import scripted_models
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.system import build_system
from langgraph.checkpoint.memory import InMemorySaver
from primitives.adapters.memory import (
    HashingEmbedder,
    InMemoryKnowledge,
    InMemoryLeases,
    InMemoryLedger,
)
from primitives.composition import compile_root
from primitives.gateway import Gateway
from primitives.messages import Act, DataPart, Message, data_of, new_message
from primitives.state import checkpoint_serde

APP_ROOT = Path(__file__).resolve().parents[1]
CONFIG = APP_ROOT / "config"
KNOWLEDGE_ROOT = APP_ROOT / "knowledge"
CORE_SRC = APP_ROOT.parents[1] / "packages" / "primitives" / "src"


class Clock:
    """A settable clock: tests move `now`, code under test calls the instance."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def world(clock):
    return SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)


@pytest.fixture
def slos():
    return load_slos(CONFIG / "slos.yaml")


@pytest.fixture
def knowledge():
    return InMemoryKnowledge(HashingEmbedder())


@pytest.fixture
def autonomy():
    return AutonomyState("balanced")


@pytest.fixture
def registry(world, knowledge, slos, autonomy, clock, ledger):
    return build_registry(
        world=world.as_world(),
        knowledge=knowledge,
        slos=slos,
        autonomy=autonomy,
        clock=clock,
        ledger=ledger,
    )


@pytest.fixture
def ledger():
    return InMemoryLedger()


@pytest.fixture
def rollback(registry):
    return registry.get("rollback")


@pytest.fixture
def gateway(registry, ledger, autonomy):
    return Gateway(
        registry=registry, ledger=ledger, profile_provider=autonomy.current, approver="on-call"
    )


def reply_of(actor, data, *, facts=None, gateway=None) -> Message:
    """Run actor as a durable root on one request carrying data and return its reply."""
    graph = compile_root(actor, InMemorySaver(serde=checkpoint_serde()), gateway=gateway)
    request = new_message(
        task_id="t",
        sender="boss",
        recipient=actor.name,
        act=Act.REQUEST,
        parts=[DataPart(data=data)],
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request], "facts": dict(facts or {})},
        {"configurable": {"thread_id": "t"}},
    )
    replies = [m for m in final["inbox"] if m.sender == actor.name]
    assert len(replies) == 1
    return replies[0]


def run_actor(actor, data, *, facts=None, gateway=None) -> dict:
    """Run actor on one request carrying data and return the data of its reply."""
    return data_of(reply_of(actor, data, facts=facts, gateway=gateway))


@pytest.fixture
def system_for():
    """Build a scripted offline System over a fresh SimulatedWorld, clock at the alarm.

    Returns a builder `(scenario, composition="hierarchical", commander="react",
    profile="production", models=None) -> (system, world, clock)`; models defaults to
    scripted_models for the scenario, composition and commander.
    """

    def build(
        scenario, composition="hierarchical", commander="react", profile="production", models=None
    ):
        played = SCENARIOS[scenario]
        clock = Clock(played.alarm_at)
        world = SimulatedWorld(played, clock, start=0)
        knowledge = InMemoryKnowledge(HashingEmbedder())
        ingest_corpus(knowledge, KNOWLEDGE_ROOT)
        system = build_system(
            AppConfig(composition=composition, commander=commander),
            slos=load_slos(CONFIG / "slos.yaml", profile),
            world=world.as_world(),
            knowledge=knowledge,
            models=models or scripted_models(scenario, composition, commander),
            ledger=InMemoryLedger(),
            leases=InMemoryLeases(),
            checkpointer=InMemorySaver(serde=checkpoint_serde()),
            clock=clock,
        )
        return system, world, clock

    return build


@pytest.fixture
def aws_env(monkeypatch):
    """Fake AWS credentials and region, so boto3 clients build without reaching AWS."""
    for name, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SECURITY_TOKEN": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_REGION": "us-east-1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_PROFILE", raising=False)


@pytest.fixture(autouse=True)
def no_langsmith_tracing(monkeypatch):
    """Keep every test from tracing to LangSmith, whatever the developer's environment says."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


API_SCENARIO = SCENARIOS["bad-deploy"]
HTTP_TASK = "inc-http-1"
SINCE = "2026-12-01T10:00:00.000+0000"
APPROVER_ARN = "arn:aws:sts::123456789012:assumed-role/OnCall/alice"

API_ENV = {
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
    "TELEGRAM_SECRET_ARN": "arn:aws:secretsmanager:us-east-1:123456789012:secret:telegram",
    "AWS_REGION": "us-east-1",
}


class ApiStack:
    """Fakes for every dependency of the deployed responder, built at most once per test."""

    def __init__(self):
        self.clock = Clock(API_SCENARIO.alarm_at)
        self.ledger = InMemoryLedger()
        self.knowledge = InMemoryKnowledge(HashingEmbedder())
        ingest_corpus(self.knowledge, KNOWLEDGE_ROOT)
        self.world = SimulatedWorld(API_SCENARIO, self.clock, start=0)
        self.sent = []
        self.builds = 0
        self.worker = None

    def build(self):
        self.builds += 1
        leases = InMemoryLeases()
        checkpointer = InMemorySaver(serde=checkpoint_serde())
        factories = Factories(
            ledger=lambda table: self.ledger,
            leases=lambda table: leases,
            knowledge=lambda table, region: self.knowledge,
            checkpointer=lambda table, bucket: checkpointer,
            models=lambda ids, region: scripted_models("bad-deploy", "hierarchical", "react"),
            world=lambda env, slos, clock: self.world.as_world(),
            secret=lambda arn, region: dumps(
                {"token": "123456:ABC-def", "secret": "s3cret", "chats": {"1001": "on-call"}}
            ),
            sender=lambda token: self.bot,
            clock=self.clock,
        )
        self.worker = build_worker(API_ENV, factories=factories)
        return self.worker

    def bot(self, method, payload):
        self.sent.append((method, payload))
        return {"ok": True}


def identity(arn=APPROVER_ARN):
    context = {"authorizer": {"iam": {"userArn": arn, "userId": "AIDAEXAMPLE"}}}
    return {IDENTITY_HEADER: dumps(context)}


def alarm_input(task_id=HTTP_TASK, message_id="http-alarm-1", **extra):
    return {
        "id": message_id,
        "task_id": task_id,
        "recipient": "incident",
        "act": "request",
        "parts": [
            {
                "kind": "data",
                "data": {
                    "slo": API_SCENARIO.alarm_slo,
                    "alarm": f"{API_SCENARIO.alarm_slo}-fast-burn",
                    "burn": "fast-burn",
                    "since": SINCE,
                },
            }
        ],
        **extra,
    }


def invoke(client, payload, headers=None):
    return client.post("/incident/invoke", json={"input": payload}, headers=headers)
