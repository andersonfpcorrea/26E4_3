from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from primitives.actors import ActorContext, FunctionActor, HumanActor, as_node
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, Message, data_of, new_message
from primitives.state import Blackboard, checkpoint_serde, latest_for, merge_facts
from primitives.watchdog import Watchdog


def test_function_actor_node_appends_reply():
    echo = FunctionActor(
        "echo",
        lambda m, c: [
            new_message(
                task_id=m.task_id, sender="echo", recipient=m.sender, act=Act.RESULT, parts=m.parts
            )
        ],
    )
    node = as_node(echo, gateway=None)
    inbound = new_message(task_id="t", sender="caller", recipient="echo", act=Act.REQUEST)
    update = node({"task_id": "t", "inbox": [inbound], "facts": {}})
    assert update["inbox"][0].recipient == "caller" and update["inbox"][0].act is Act.RESULT


def test_node_prefixes_data_keys_into_facts():
    actor = FunctionActor(
        "calc",
        lambda m, c: [
            new_message(
                task_id=m.task_id,
                sender="calc",
                recipient=m.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"total": 3})],
            )
        ],
    )
    inbound = new_message(task_id="t", sender="caller", recipient="calc", act=Act.REQUEST)
    update = as_node(actor, gateway=None)({"task_id": "t", "inbox": [inbound], "facts": {}})
    assert update["facts"] == {"calc.total": 3}


def test_node_is_noop_without_inbound_message():
    actor = FunctionActor("calc", lambda m, c: [])
    assert as_node(actor, gateway=None)({"task_id": "t", "inbox": [], "facts": {}}) == {}


def test_latest_for_returns_last_addressed_message():
    first = new_message(task_id="t", sender="a", recipient="b", act=Act.INFORM)
    other = new_message(task_id="t", sender="a", recipient="c", act=Act.INFORM)
    last = new_message(task_id="t", sender="a", recipient="b", act=Act.INFORM)
    state: Blackboard = {"task_id": "t", "inbox": [first, other, last], "facts": {}}
    assert latest_for(state, "b") is last
    assert latest_for(state, "z") is None


def test_merge_facts_later_wins():
    assert merge_facts({"a": 1, "b": 1}, {"b": 2}) == {"a": 1, "b": 2}


def test_human_actor_reinterrupts_on_wrong_sender():
    human = HumanActor("human")
    graph = StateGraph(Blackboard)
    graph.add_node("human", as_node(human, gateway=None))
    graph.add_edge(START, "human")
    graph.add_edge("human", END)
    app = graph.compile(checkpointer=InMemorySaver(serde=checkpoint_serde()))
    config: RunnableConfig = {"configurable": {"thread_id": "t2"}}
    ask = new_message(task_id="t", sender="agent", recipient="human", act=Act.REQUEST)
    app.invoke({"task_id": "t", "inbox": [ask], "facts": {}}, config)
    impostor = new_message(
        task_id="t", sender="mallory", recipient="agent", act=Act.RESULT, in_reply_to=ask.id
    )
    second: dict[str, Any] = app.invoke(Command(resume=impostor), config)
    assert "__interrupt__" in second
    genuine = new_message(
        task_id="t", sender="human", recipient="agent", act=Act.RESULT, in_reply_to=ask.id
    )
    final = app.invoke(Command(resume=genuine), config)
    assert final["inbox"][-1].sender == "human"


def _human_app():
    graph = StateGraph(Blackboard)
    graph.add_node("human", as_node(HumanActor("human"), gateway=None))
    graph.add_edge(START, "human")
    graph.add_edge("human", END)
    return graph.compile(checkpointer=InMemorySaver(serde=checkpoint_serde()))


def test_human_actor_keeps_waiting_on_wrong_in_reply_to():
    app = _human_app()
    config: RunnableConfig = {"configurable": {"thread_id": "t3"}}
    ask = new_message(task_id="t", sender="agent", recipient="human", act=Act.REQUEST)
    app.invoke({"task_id": "t", "inbox": [ask], "facts": {}}, config)
    stray = new_message(
        task_id="t", sender="human", recipient="agent", act=Act.RESULT, in_reply_to="other"
    )
    assert "__interrupt__" in app.invoke(Command(resume=stray), config)


def test_human_actor_keeps_waiting_on_unparseable_reply():
    app = _human_app()
    config: RunnableConfig = {"configurable": {"thread_id": "t4"}}
    ask = new_message(task_id="t", sender="agent", recipient="human", act=Act.REQUEST)
    app.invoke({"task_id": "t", "inbox": [ask], "facts": {}}, config)
    assert "__interrupt__" in app.invoke(Command(resume={"garbage": 1}), config)


def test_node_does_not_rehandle_an_answered_message():
    handled: list[str] = []

    def reply(m, c):
        handled.append(m.id)
        return [
            new_message(
                task_id=m.task_id,
                sender="echo",
                recipient=m.sender,
                act=Act.RESULT,
                causal_parent=m.id,
            )
        ]

    node = as_node(FunctionActor("echo", reply), gateway=None)
    inbound = new_message(task_id="t", sender="caller", recipient="echo", act=Act.REQUEST)
    first = node({"task_id": "t", "inbox": [inbound], "facts": {}})
    second = node({"task_id": "t", "inbox": [inbound, *first["inbox"]], "facts": {}})
    assert second == {} and handled == [inbound.id]


def test_checkpoint_serde_lives_with_the_blackboard():
    serde = checkpoint_serde()
    message = new_message(task_id="t", sender="a", recipient="b", act=Act.INFORM)
    assert serde.loads_typed(serde.dumps_typed(message)) == message


def _caller(name: str, calls: list[tuple[str, str | None]], capabilities=("list_deploys",)):
    def act(m, c):
        results = [c.call(capability, {}, key=key) for capability, key in calls]
        return [
            new_message(
                task_id=m.task_id,
                sender=name,
                recipient=m.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"statuses": [r.status for r in results]})],
                causal_parent=m.id,
            )
        ]

    return FunctionActor(name, act, capabilities)


def test_context_call_binds_actor_task_and_deterministic_call_ids(gw):
    actor = _caller("scout", [("list_deploys", None), ("list_deploys", None)])
    inbound = new_message(task_id="t", sender="caller", recipient="scout", act=Act.REQUEST)
    state = {"task_id": "t", "inbox": [inbound], "facts": {}}
    node = as_node(actor, gateway=gw)
    node(state)
    node(state)
    keys = [e.dedupe_key for e in gw.ledger.read("t")]
    assert keys == [f"call:scout:{inbound.id}:0", f"call:scout:{inbound.id}:1"]


def test_context_call_is_limited_to_declared_capabilities(gw, calls):
    actor = _caller("scout", [("list_deploys", None)], capabilities=())
    inbound = new_message(task_id="t", sender="caller", recipient="scout", act=Act.REQUEST)
    update = as_node(actor, gateway=gw)({"task_id": "t", "inbox": [inbound], "facts": {}})
    assert update["facts"] == {"scout.statuses": ["refused"]} and calls == []


def test_context_call_key_is_namespaced_by_task_and_actor(gw):
    actor = _caller("scout", [("list_deploys", "tool-7")])
    inbound = new_message(task_id="t", sender="caller", recipient="scout", act=Act.REQUEST)
    as_node(actor, gateway=gw)({"task_id": "t", "inbox": [inbound], "facts": {}})
    assert gw.ledger.find("t", "call:t:scout:tool-7") is not None


def test_context_call_without_gateway_is_refused():
    actor = _caller("scout", [("list_deploys", None)])
    inbound = new_message(task_id="t", sender="caller", recipient="scout", act=Act.REQUEST)
    update = as_node(actor, gateway=None)({"task_id": "t", "inbox": [inbound], "facts": {}})
    assert update["facts"] == {"scout.statuses": ["refused"]}


def _replying(name: str, **overrides):
    def act(m, c):
        fields = {
            "task_id": m.task_id,
            "sender": name,
            "recipient": m.sender,
            "act": Act.RESULT,
            "parts": [DataPart(data={"total": 3})],
            "causal_parent": m.id,
        }
        return [new_message(**{**fields, **overrides})]

    return FunctionActor(name, act)


@pytest.mark.parametrize("overrides", [{"sender": "impostor"}, {"task_id": "elsewhere"}])
def test_node_rejects_outputs_with_foreign_sender_or_task(overrides):
    inbound = new_message(task_id="t", sender="caller", recipient="calc", act=Act.REQUEST)
    node = as_node(_replying("calc", **overrides), gateway=None)
    update = node({"task_id": "t", "inbox": [inbound], "facts": {}})
    [error] = update["inbox"]
    assert (error.sender, error.recipient, error.task_id, error.act) == (
        "calc",
        "caller",
        "t",
        Act.ERROR,
    )
    assert data_of(error) == {"error": "invalid-output"}
    assert update["facts"] == {}


def test_node_does_not_publish_facts_from_errors():
    inbound = new_message(task_id="t", sender="caller", recipient="calc", act=Act.REQUEST)
    node = as_node(_replying("calc", act=Act.ERROR), gateway=None)
    assert node({"task_id": "t", "inbox": [inbound], "facts": {}})["facts"] == {}


def test_watchdog_retries_are_refused_for_effect_holders(gw):
    effect_holder = FunctionActor("fixer", lambda m, c: [], ("list_deploys", "rollback"))
    with pytest.raises(ValueError, match="fixer"):
        as_node(effect_holder, gateway=gw, watchdog=Watchdog(max_attempts=2))
    as_node(effect_holder, gateway=gw, watchdog=Watchdog(max_attempts=1))
    reader = FunctionActor("reader", lambda m, c: [], ("list_deploys",))
    as_node(reader, gateway=gw, watchdog=Watchdog(max_attempts=3))


def test_actor_cannot_reach_raw_gateway(gw):
    c = ActorContext(
        task_id="t",
        facts={},
        actor="a",
        capabilities=("list_deploys",),
        inbound_id="m",
        gateway=gw,
    )
    assert not hasattr(c, "gateway")
    assert not any(isinstance(getattr(c, name), type(gw)) for name in dir(c) if name[0] != "_")


def test_context_exposes_shared_facts_and_only_its_own_private_memory():
    facts = {"calc.total": 3, "private.lead.transcript": ["mine"], "private.spy.x": 1}
    context = ActorContext(task_id="t", facts=facts, actor="lead")
    assert context.facts == {"calc.total": 3}
    assert context.private == {"transcript": ["mine"]}


def test_node_stores_remembered_values_in_the_actors_private_namespace():
    def handle(message: Message, context: ActorContext) -> list[Message]:
        context.remember("count", context.private.get("count", 0) + 1)
        return [
            new_message(
                task_id=message.task_id,
                sender="lead",
                recipient=message.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"count": "public"})],
            )
        ]

    inbound = new_message(task_id="t", sender="caller", recipient="lead", act=Act.REQUEST)
    node = as_node(FunctionActor("lead", handle), gateway=None)
    update = node({"task_id": "t", "inbox": [inbound], "facts": {"private.lead.count": 1}})
    assert update["facts"] == {"private.lead.count": 2, "lead.count": "public"}


def test_other_actors_cannot_read_private_memory():
    seen: list[ActorContext] = []

    def spy(message: Message, context: ActorContext) -> list[Message]:
        seen.append(context)
        return []

    inbound = new_message(task_id="t", sender="caller", recipient="spy", act=Act.REQUEST)
    as_node(FunctionActor("spy", spy), gateway=None)(
        {"task_id": "t", "inbox": [inbound], "facts": {"private.lead.transcript": ["secret"]}}
    )
    assert seen[0].facts == {} and seen[0].private == {}


def test_published_facts_cannot_forge_private_memory():
    actor = FunctionActor(
        "private",
        lambda m, c: [
            new_message(
                task_id=m.task_id,
                sender="private",
                recipient=m.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"lead.transcript": ["forged"], "ok": 1})],
            )
        ],
    )
    inbound = new_message(task_id="t", sender="caller", recipient="private", act=Act.REQUEST)
    update = as_node(actor, gateway=None)({"task_id": "t", "inbox": [inbound], "facts": {}})
    assert update["facts"] == {}


def test_invalid_output_discards_remembered_values():
    def handle(message: Message, context: ActorContext) -> list[Message]:
        context.remember("x", 1)
        return [new_message(task_id="other", sender="lead", recipient="caller", act=Act.RESULT)]

    inbound = new_message(task_id="t", sender="caller", recipient="lead", act=Act.REQUEST)
    update = as_node(FunctionActor("lead", handle), gateway=None)(
        {"task_id": "t", "inbox": [inbound], "facts": {}}
    )
    assert update["facts"] == {}


def test_call_hands_the_gateway_the_node_shared_facts_not_the_actors_edits(gw, risk_inputs):
    facts = {"consensus.score": 0.9, "claims": [1], "private.a.secret": "x"}
    context = ActorContext(
        task_id="t", facts=facts, actor="a", capabilities=("set_flag",), gateway=gw
    )
    context.facts["consensus.score"] = 1.0
    context.facts["claims"].append(2)
    context.call("set_flag", {"flag": "x", "on": True})
    assert risk_inputs["facts"] == [{"consensus.score": 0.9, "claims": [1]}]


def test_node_calls_carry_the_blackboard_facts(gw, risk_inputs):
    def act(message: Message, context: ActorContext) -> list[Message]:
        context.call("set_flag", {"flag": "x", "on": True})
        return []

    actor = FunctionActor("a", act, ("set_flag",))
    inbound = new_message(task_id="t", sender="boss", recipient="a", act=Act.REQUEST)
    as_node(actor, gateway=gw)(
        {"task_id": "t", "inbox": [inbound], "facts": {"intake.fast_burn": True}}
    )
    assert risk_inputs["facts"] == [{"intake.fast_burn": True}]


def reporting_actor(calls):
    def handle(message: Message, context: ActorContext) -> list[Message]:
        context.report(calls)
        return [
            new_message(
                task_id=message.task_id,
                sender="remote",
                recipient=message.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"x": 1})],
            )
        ]

    return FunctionActor("remote", handle)


def test_reported_calls_are_ledgered_as_reported_with_the_actor_forced(gw, ledger):
    actor = reporting_actor([{"actor": "forged", "origin": "local", "capability": "q"}])
    inbound = new_message(task_id="t", sender="caller", recipient="remote", act=Act.REQUEST)
    node = as_node(actor, gateway=gw)
    state = {"task_id": "t", "inbox": [inbound], "facts": {}}
    update = node(state)
    node(state)
    reported = [e for e in ledger.read("t") if e.kind is EntryKind.REPORTED_CALL]
    assert [e.payload for e in reported] == [
        {"actor": "remote", "origin": "remote", "capability": "q"}
    ]
    assert not any(e.kind is EntryKind.CAPABILITY_CALL for e in ledger.read("t"))
    assert update["facts"] == {"remote.x": 1}
    assert all("q" not in str(m.parts) for m in update["inbox"])


def test_reported_calls_of_an_invalid_output_are_dropped(gw, ledger):
    def handle(message: Message, context: ActorContext) -> list[Message]:
        context.report([{"capability": "q"}])
        return [new_message(task_id="other", sender="remote", recipient="caller", act=Act.RESULT)]

    inbound = new_message(task_id="t", sender="caller", recipient="remote", act=Act.REQUEST)
    as_node(FunctionActor("remote", handle), gateway=gw)(
        {"task_id": "t", "inbox": [inbound], "facts": {}}
    )
    assert not any(e.kind is EntryKind.REPORTED_CALL for e in ledger.read("t"))


def test_reported_calls_without_a_gateway_are_not_recorded():
    inbound = new_message(task_id="t", sender="caller", recipient="remote", act=Act.REQUEST)
    update = as_node(reporting_actor([{"capability": "q"}]), gateway=None)(
        {"task_id": "t", "inbox": [inbound], "facts": {}}
    )
    assert update["facts"] == {"remote.x": 1}
