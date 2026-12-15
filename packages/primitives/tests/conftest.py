from collections.abc import Mapping
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from primitives.actors import ActorContext, FunctionActor
from primitives.adapters.memory import InMemoryLeases, InMemoryLedger
from primitives.capabilities import (
    Capability,
    CapabilityRegistry,
    EffectProfile,
    Mode,
    Reach,
    capability,
)
from primitives.composition import sequence
from primitives.gateway import CallResult, Gateway
from primitives.messages import Act, DataPart, Message, new_message
from primitives.policy import NO_URGENCY, PROFILES, AutonomyProfile, Urgency
from primitives.risk import RiskContext
from primitives.runtime import Concurrency, Runtime
from primitives.state import checkpoint_serde
from pydantic import BaseModel
from pytest import fixture


class RollbackInput(BaseModel):
    service: str = "svc"


class FlagInput(BaseModel):
    flag: str = "f"


class QueryInput(BaseModel):
    key: str = "k"


@fixture
def rollback_cap() -> Capability:
    @capability(
        name="rollback",
        description="Roll back a deployment",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=4, reach=Reach.ALL, reversible=True),
    )
    def rollback(args: RollbackInput) -> str:
        return f"rolled back {args.service}"

    return rollback


@fixture
def flag_cap() -> Capability:
    @capability(
        name="toggle_flag",
        description="Toggle a feature flag",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SERVICE, reversible=True),
    )
    def toggle_flag(args: FlagInput) -> str:
        return f"toggled {args.flag}"

    return toggle_flag


@fixture
def query_cap() -> Capability:
    @capability(name="read_metric", description="Read a metric", mode=Mode.QUERY)
    def read_metric(args: QueryInput) -> str:
        return f"value of {args.key}"

    return read_metric


class DeployQuery(BaseModel):
    service: str = "svc"


class SetFlagInput(BaseModel):
    flag: str
    on: bool


@fixture
def calls() -> list[tuple[str, dict[str, Any]]]:
    return []


@fixture
def risk_inputs() -> dict[str, Any]:
    return {
        "context": RiskContext(decision_score=0.81),
        "urgency": NO_URGENCY,
        "seen": [],
        "facts": [],
    }


@fixture
def ledger() -> InMemoryLedger:
    return InMemoryLedger()


@fixture
def gateway_registry(calls: list[tuple[str, dict[str, Any]]]) -> CapabilityRegistry:
    @capability(name="list_deploys", description="List recent deploys", mode=Mode.QUERY)
    def list_deploys(args: DeployQuery) -> list[str]:
        calls.append(("list_deploys", args.model_dump()))
        return [f"{args.service}@v1", f"{args.service}@v2"]

    @capability(
        name="rollback",
        description="Roll back a deployment",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=4, reach=Reach.ALL, reversible=True),
    )
    def rollback(args: RollbackInput) -> str:
        calls.append(("rollback", args.model_dump()))
        return f"rolled back {args.service}"

    @capability(
        name="set_flag",
        description="Set a feature flag",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SERVICE, reversible=True),
    )
    def set_flag(args: SetFlagInput) -> str:
        calls.append(("set_flag", args.model_dump()))
        return f"{args.flag}={args.on}"

    @capability(
        name="restart",
        description="Restart a service, failing midway",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=1, reach=Reach.SINGLE, reversible=True),
    )
    def restart(args: RollbackInput) -> str:
        calls.append(("restart", args.model_dump()))
        raise RuntimeError(f"restart of {args.service} failed")

    @capability(
        name="snapshot",
        description="Take a snapshot returning an opaque handle",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=1, reach=Reach.SINGLE, reversible=True),
    )
    def snapshot(args: RollbackInput) -> object:
        calls.append(("snapshot", args.model_dump()))
        return object()

    @capability(
        name="drain",
        description="Drain a node after an in-handler confirmation",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=1, reach=Reach.SINGLE, reversible=True),
    )
    def drain(args: RollbackInput) -> str:
        calls.append(("drain", args.model_dump()))
        return f"drained {args.service} after {interrupt('confirm drain')}"

    return CapabilityRegistry([list_deploys, rollback, set_flag, restart, snapshot, drain])


@fixture
def active_profile() -> dict[str, AutonomyProfile]:
    return {"profile": PROFILES["balanced"]}


@fixture
def gw(
    gateway_registry: CapabilityRegistry,
    ledger: InMemoryLedger,
    risk_inputs: dict[str, Any],
    active_profile: dict[str, AutonomyProfile],
) -> Gateway:
    def risk(
        task_id: str, actor: str, capability: Capability, facts: Mapping[str, Any]
    ) -> tuple[RiskContext, Urgency]:
        risk_inputs["seen"].append((task_id, actor, capability.name))
        risk_inputs["facts"].append(dict(facts))
        return risk_inputs["context"], risk_inputs["urgency"]

    return Gateway(
        registry=gateway_registry,
        ledger=ledger,
        profile_provider=lambda: active_profile["profile"],
        approver="on-call",
        risk_provider=risk,
    )


class GatewayState(TypedDict, total=False):
    result: CallResult


@fixture
def graph_with_gateway(gw: Gateway):
    def act(state: GatewayState, config: RunnableConfig) -> dict[str, CallResult]:
        task_id = config["configurable"]["thread_id"]
        result = gw.call(
            task_id=task_id,
            actor="remediator",
            allowed=["list_deploys", "rollback"],
            name="rollback",
            args={"service": "checkout"},
            call_id=f"remediator:{task_id}:rollback",
        )
        return {"result": result}

    builder = StateGraph(GatewayState)
    builder.add_node("act", act)
    builder.add_edge(START, "act")
    builder.add_edge("act", END)
    return builder.compile(checkpointer=InMemorySaver(serde=checkpoint_serde([CallResult])))


def ctx(gateway: Gateway | None = None, actor: Any = None) -> ActorContext:
    return ActorContext(
        task_id="t",
        facts={},
        actor=actor.name if actor is not None else "test",
        capabilities=actor.capabilities if actor is not None else (),
        inbound_id="in",
        gateway=gateway,
    )


@fixture
def echo_factory():
    def make(name: str) -> FunctionActor:
        return FunctionActor(
            name,
            lambda m, c: [
                new_message(
                    task_id=m.task_id,
                    sender=name,
                    recipient=m.sender,
                    act=Act.RESULT,
                    parts=m.parts,
                    in_reply_to=m.id,
                    causal_parent=m.id,
                )
            ],
        )

    return make


@fixture
def scripted_lead():
    def make(names: list[str], name: str = "lead") -> FunctionActor:
        seen: dict[str, str] = {}

        def lead(message: Message, context: ActorContext) -> list[Message]:
            if message.sender not in names:
                seen["caller"] = message.sender
                position = 0
            else:
                position = names.index(message.sender) + 1
            if position < len(names):
                return [
                    new_message(
                        task_id=message.task_id,
                        sender=name,
                        recipient=names[position],
                        act=Act.DELEGATE,
                        parts=message.parts,
                        causal_parent=message.id,
                    )
                ]
            return [
                new_message(
                    task_id=message.task_id,
                    sender=name,
                    recipient=seen.get("caller", message.sender),
                    act=Act.RESULT,
                    parts=message.parts,
                    causal_parent=message.id,
                )
            ]

        return FunctionActor(name, lead)

    return make


@fixture
def effect_calls() -> list[dict[str, Any]]:
    return []


@fixture
def gw_with_query(effect_calls: list[dict[str, Any]]) -> Gateway:
    @capability(name="list_deploys", description="List recent deploys", mode=Mode.QUERY)
    def list_deploys(args: DeployQuery) -> list[str]:
        return [f"{args.service}:v1"]

    @capability(
        name="rollback",
        description="Roll back a deployment",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=4, reach=Reach.ALL, reversible=True),
    )
    def rollback(args: RollbackInput) -> str:
        effect_calls.append(args.model_dump())
        return f"rolled back {args.service}"

    return Gateway(
        registry=CapabilityRegistry([list_deploys, rollback]),
        ledger=InMemoryLedger(),
        profile_provider=lambda: PROFILES["balanced"],
        approver="on-call",
    )


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@fixture
def alarm() -> Message:
    return new_message(task_id="inc-1", sender="pager", recipient="ops", act=Act.REQUEST)


@fixture
def follow_up(alarm: Message) -> Message:
    return new_message(task_id=alarm.task_id, sender="pager", recipient="ops", act=Act.INFORM)


@fixture
def make_runtime(fake_clock: FakeClock, rollback_cap: Capability):
    def make(
        concurrency: Concurrency = Concurrency.ENQUEUE,
        leases: InMemoryLeases | None = None,
        fail: bool = False,
    ) -> Runtime:
        shared = InMemoryLedger()
        gateway = Gateway(
            registry=CapabilityRegistry([rollback_cap]),
            ledger=shared,
            profile_provider=lambda: PROFILES["balanced"],
            approver="on-call",
        )

        def remediate(message: Message, context: ActorContext) -> list[Message]:
            if fail:
                raise RuntimeError("remediator crashed")
            result = context.call("rollback", {"service": "checkout"})
            return [
                new_message(
                    task_id=message.task_id,
                    sender="remediator",
                    recipient=message.sender,
                    act=Act.RESULT,
                    parts=[DataPart(data={"status": result.status})],
                    in_reply_to=message.id,
                    causal_parent=message.id,
                )
            ]

        root = sequence("ops", [FunctionActor("remediator", remediate, ("rollback",))])
        return Runtime(
            root=root,
            ledger=shared,
            leases=leases if leases is not None else InMemoryLeases(),
            checkpointer=InMemorySaver(serde=checkpoint_serde()),
            concurrency=concurrency,
            clock=fake_clock,
            gateway=gateway,
        )

    return make


@fixture
def rt(make_runtime):
    return make_runtime()


@fixture
def held_leases(follow_up: Message, fake_clock: FakeClock):
    leases = InMemoryLeases()
    leases.acquire(follow_up.task_id, "other-worker", 300, fake_clock())
    return leases


@fixture
def rt_with_held_lease(make_runtime, held_leases):
    return make_runtime(leases=held_leases)


@fixture
def rt_reject_with_held_lease(make_runtime, held_leases):
    return make_runtime(concurrency=Concurrency.REJECT, leases=held_leases)
