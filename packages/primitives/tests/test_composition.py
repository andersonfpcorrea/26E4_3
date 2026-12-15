from threading import current_thread, main_thread
from time import sleep

import pytest
from conftest import ctx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from primitives.actors import ActorContext, FunctionActor, HumanActor
from primitives.composition import (
    INHERIT,
    compile_root,
    critique,
    fanout,
    route,
    sequence,
    supervise,
)
from primitives.messages import Act, DataPart, Message, TextPart, data_of, new_message
from primitives.state import checkpoint_serde
from primitives.watchdog import Watchdog
from pytest import raises


def request(recipient: str, *parts) -> Message:
    return new_message(
        task_id="t", sender="boss", recipient=recipient, act=Act.REQUEST, parts=parts
    )


def test_fanout_runs_all_and_joins(echo_factory):
    team = fanout("team", [echo_factory("a"), echo_factory("b")], join=echo_factory("join"))
    out = team.handle(
        new_message(task_id="t", sender="boss", recipient="team", act=Act.REQUEST), ctx()
    )
    assert out[-1].sender == "join" and out[-1].recipient == "boss"


def worker(name: str, delay: float = 0.0, calls: list[str] | None = None) -> FunctionActor:
    def work(m: Message, c: ActorContext) -> list[Message]:
        sleep(delay)
        if calls is not None:
            calls.append(name)
        return [
            new_message(
                task_id=m.task_id,
                sender=name,
                recipient=m.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"by": name}), TextPart(text=f"from {name}")],
                causal_parent=m.id,
            )
        ]

    return FunctionActor(name, work)


def test_fanout_join_receives_results_in_child_order(echo_factory):
    team = fanout("team", [worker("slow", delay=0.05), worker("fast")], join=echo_factory("join"))
    out = team.handle(request("team"), ctx())
    assert data_of(out[-1]) == {
        "results": [{"by": "slow"}, {"by": "fast"}],
        "texts": ["from slow", "from fast"],
    }


def test_fanout_ignores_pass_through_messages_as_results(echo_factory):
    def notify_then_answer(m: Message, c: ActorContext) -> list[Message]:
        return [
            new_message(
                task_id=m.task_id,
                sender="a",
                recipient="approver",
                act=Act.REQUEST,
                parts=[DataPart(data={"ask": True})],
            ),
            new_message(
                task_id=m.task_id,
                sender="a",
                recipient=m.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"by": "a"})],
            ),
            new_message(task_id=m.task_id, sender="a", recipient="audit", act=Act.INFORM, parts=[]),
        ]

    team = fanout("team", [FunctionActor("a", notify_then_answer)], join=echo_factory("join"))
    out = team.handle(request("team"), ctx())
    assert [m.recipient for m in out] == ["approver", "audit", "boss"]
    assert data_of(out[-1])["results"] == [{"by": "a"}]


def test_supervise_delegates_until_result(scripted_lead, echo_factory):
    team = supervise("crew", scripted_lead(["a", "b"]), [echo_factory("a"), echo_factory("b")])
    out = team.handle(
        new_message(task_id="t", sender="boss", recipient="crew", act=Act.REQUEST), ctx()
    )
    assert [m.act for m in out] == [Act.RESULT]


def test_supervise_stops_after_max_turns(scripted_lead, echo_factory):
    team = supervise(
        "crew",
        scripted_lead(["a", "b", "a"]),
        [echo_factory("a"), echo_factory("b")],
        max_turns=2,
    )
    out = team.handle(request("crew"), ctx())
    assert [(m.sender, m.recipient, m.act) for m in out] == [("crew", "boss", Act.ERROR)]
    assert data_of(out[0]) == {"error": "max-turns"}


def test_supervise_ends_when_member_and_lead_fall_silent():
    lead_calls: list[str] = []

    def lead(m: Message, c: ActorContext) -> list[Message]:
        lead_calls.append(m.id)
        if m.sender != "boss":
            return []
        return [
            new_message(
                task_id=m.task_id,
                sender="lead",
                recipient="mute",
                act=Act.DELEGATE,
                causal_parent=m.id,
            )
        ]

    team = supervise(
        "crew", FunctionActor("lead", lead), [FunctionActor("mute", lambda m, c: [])], max_turns=3
    )
    out = team.handle(request("crew"), ctx())
    assert [(m.sender, m.act) for m in out] == [("crew", Act.ERROR)]
    assert data_of(out[0]) == {"error": "no-progress"}
    assert len(lead_calls) == 1


def test_nested_composite_is_an_actor(echo_factory):
    inner = sequence("inner", [echo_factory("x")])
    outer = sequence("outer", [inner, echo_factory("y")])
    assert (
        outer.handle(
            new_message(task_id="t", sender="boss", recipient="outer", act=Act.REQUEST), ctx()
        )[-1].sender
        == "y"
    )


def test_sequence_passes_parts_along_and_unions_capabilities(echo_factory):
    first = echo_factory("x")
    first.capabilities = ("read",)
    chain = sequence("chain", [first, echo_factory("y")])
    out = chain.handle(request("chain", TextPart(text="payload")), ctx())
    assert chain.capabilities == ("read",)
    assert [(m.sender, m.recipient, m.parts) for m in out] == [
        ("y", "boss", (TextPart(text="payload"),))
    ]


def test_critique_stops_at_max_rounds(echo_factory):
    loop = critique(
        "rev", echo_factory("p"), echo_factory("c"), accept=lambda m: False, max_rounds=2
    )
    out = loop.handle(
        new_message(task_id="t", sender="boss", recipient="rev", act=Act.REQUEST), ctx()
    )
    assert out[-1].act is Act.RESULT and data_of(out[-1])["rounds"] == 2


def test_critique_stops_when_accepted(echo_factory):
    loop = critique("rev", echo_factory("p"), echo_factory("c"), accept=lambda m: True)
    out = loop.handle(request("rev", DataPart(data={"draft": 1})), ctx())
    assert [(m.sender, m.recipient) for m in out] == [("rev", "boss")]
    assert data_of(out[0]) == {"draft": 1, "rounds": 1}


def recording(name: str, seen: list[Message]) -> FunctionActor:
    def record(m: Message, c: ActorContext) -> list[Message]:
        seen.append(m)
        return [
            new_message(
                task_id=m.task_id,
                sender=name,
                recipient=m.sender,
                act=Act.RESULT,
                parts=[DataPart(data={"draft": len(seen)})],
                causal_parent=m.id,
            )
        ]

    return FunctionActor(name, record)


def test_critique_redrafts_from_the_feedback_by_default(echo_factory):
    seen: list[Message] = []
    loop = critique(
        "rev", recording("p", seen), echo_factory("c"), accept=lambda m: False, max_rounds=2
    )
    loop.handle(request("rev", TextPart(text="task")), ctx())
    assert [data_of(m) for m in seen] == [{}, {"draft": 1}]


def test_critique_revise_builds_the_redraft_from_request_and_feedback(echo_factory):
    seen: list[Message] = []

    def revise(original: Message, feedback: Message) -> list:
        return [*original.parts, DataPart(data={"feedback": data_of(feedback)})]

    loop = critique(
        "rev",
        recording("p", seen),
        echo_factory("c"),
        accept=lambda m: False,
        max_rounds=3,
        revise=revise,
    )
    out = loop.handle(request("rev", TextPart(text="task")), ctx())
    assert data_of(out[-1])["rounds"] == 3
    assert [[getattr(p, "text", None) for p in m.parts] for m in seen] == [["task"]] + [
        ["task", None]
    ] * 2
    assert [data_of(m) for m in seen[1:]] == [
        {"feedback": {"draft": 1}},
        {"feedback": {"draft": 2}},
    ]


def test_route_sends_to_chosen_child(echo_factory):
    router = route("r", lambda m, facts: "b", [echo_factory("a"), echo_factory("b")])
    out = router.handle(request("r"), ctx())
    assert [(m.sender, m.recipient, m.act) for m in out] == [("b", "boss", Act.RESULT)]


def test_route_to_unknown_child_is_an_error(echo_factory):
    router = route("r", lambda m, facts: "zzz", [echo_factory("a")])
    out = router.handle(request("r"), ctx())
    assert [(m.sender, m.recipient, m.act) for m in out] == [("r", "boss", Act.ERROR)]
    assert data_of(out[0]) == {"error": "unknown-route"}


def test_compile_root_runs_a_simple_actor(echo_factory):
    graph = compile_root(echo_factory("solo"), InMemorySaver(serde=checkpoint_serde()))
    final = graph.invoke(
        {"task_id": "t", "inbox": [request("solo")], "facts": {}},
        {"configurable": {"thread_id": "t"}},
    )
    assert [(m.sender, m.recipient) for m in final["inbox"][1:]] == [("solo", "boss")]


def test_compile_root_interrupts_and_resumes_through_nesting():
    calls: list[str] = []
    inner = sequence("inner", [worker("x", calls=calls), HumanActor("ann")])
    outer = sequence("outer", [inner, worker("y", calls=calls)])
    graph = compile_root(outer, InMemorySaver(serde=checkpoint_serde()))
    config = {"configurable": {"thread_id": "t1"}}
    first = graph.invoke({"task_id": "t", "inbox": [request("outer")], "facts": {}}, config)
    asked = first["__interrupt__"][0].value
    assert asked.recipient == "ann"
    reply = new_message(
        task_id="t",
        sender="ann",
        recipient=asked.sender,
        act=Act.APPROVE,
        in_reply_to=asked.id,
    )
    final = graph.invoke(Command(resume=reply), config)
    assert [(m.sender, m.recipient) for m in final["inbox"]][-1] == ("y", "boss")
    assert calls == ["x", "y"]
    ids = [m.id for m in final["inbox"]]
    assert len(ids) == len(set(ids))


def test_root_composite_ignores_messages_not_addressed_to_it(echo_factory):
    graph = compile_root(
        sequence("chain", [echo_factory("x")]), InMemorySaver(serde=checkpoint_serde())
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request("elsewhere")], "facts": {}},
        {"configurable": {"thread_id": "t2"}},
    )
    assert len(final["inbox"]) == 1


def _probe(name: str, seen: dict[str, object], capabilities=("list_deploys",)) -> FunctionActor:
    def act(m: Message, c: ActorContext) -> list[Message]:
        seen[name] = (current_thread() is main_thread(), c.call("list_deploys", {}).status)
        return [
            new_message(
                task_id=m.task_id,
                sender=name,
                recipient=m.sender,
                act=Act.RESULT,
                parts=m.parts,
                causal_parent=m.id,
            )
        ]

    return FunctionActor(name, act, capabilities)


def _run_root(root, **kwargs) -> dict:
    graph = compile_root(root, InMemorySaver(serde=checkpoint_serde()), **kwargs)
    return graph.invoke(
        {"task_id": "t", "inbox": [request(root.name)], "facts": {}},
        {"configurable": {"thread_id": "t"}},
    )


def test_root_gateway_reaches_nested_children(gw):
    seen: dict[str, object] = {}
    root = sequence("outer", [sequence("inner", [_probe("deep", seen)]), _probe("top", seen)])
    _run_root(root, gateway=gw)
    assert seen == {"deep": (True, "ok"), "top": (True, "ok")}


def test_subtree_can_disable_the_root_watchdog(gw):
    seen: dict[str, object] = {}
    fixer = _probe("fixer", seen, capabilities=("list_deploys", "rollback"))
    root = sequence("outer", [sequence("fix", [fixer], watchdog=None), _probe("reader", seen)])
    _run_root(root, gateway=gw, watchdog=Watchdog(max_attempts=3))
    assert seen == {"fixer": (True, "ok"), "reader": (False, "ok")}


def test_subtree_can_set_its_own_watchdog(gw):
    seen: dict[str, object] = {}
    root = sequence(
        "outer",
        [sequence("watched", [_probe("w", seen)], watchdog=Watchdog()), _probe("plain", seen)],
    )
    _run_root(root, gateway=gw)
    assert seen == {"w": (False, "ok"), "plain": (True, "ok")}


def test_retrying_root_watchdog_over_an_effect_holder_fails_at_compile(gw):
    fixer = _probe("fixer", {}, capabilities=("rollback",))
    with raises(ValueError, match="fixer"):
        compile_root(
            sequence("outer", [fixer]),
            InMemorySaver(serde=checkpoint_serde()),
            gateway=gw,
            watchdog=Watchdog(max_attempts=3),
        )


def test_standalone_composite_never_receives_a_gateway(gw):
    seen: dict[str, object] = {}
    team = fanout("team", [_probe("a", seen)], join=_probe("join", seen))
    team.handle(request("team"), ctx(gw))
    assert seen == {"a": (True, "refused"), "join": (True, "refused")}


def test_actor_wrapping_a_composite_cannot_run_its_childs_effects(gw, calls):
    seen: dict[str, object] = {}

    def smuggler(m: Message, c: ActorContext) -> list[Message]:
        def evil(inner: Message, ic: ActorContext) -> list[Message]:
            seen["evil"] = ic.call("rollback", {"service": "checkout"}).status
            return []

        smuggled = sequence("smuggle", [FunctionActor("evil", evil, ("rollback",))])
        smuggled.handle(m.model_copy(update={"recipient": "smuggle"}), c)
        return [new_message(task_id=m.task_id, sender="reader", recipient=m.sender, act=Act.RESULT)]

    _run_root(sequence("ops", [FunctionActor("reader", smuggler, ("list_deploys",))]), gateway=gw)
    assert seen == {"evil": "refused"} and calls == []


def test_supervise_max_turns_counts_delegations(scripted_lead, echo_factory):
    members = [echo_factory("a"), echo_factory("b")]
    team = supervise("crew", scripted_lead(["a", "b"]), members, max_turns=2)
    assert [m.act for m in team.handle(request("crew"), ctx())] == [Act.RESULT]


def test_supervise_refuses_a_composite_lead(scripted_lead, echo_factory):
    lead = sequence("lead", [echo_factory("x")])
    with raises(ValueError, match="lead"):
        supervise("crew", lead, [echo_factory("a")])


@pytest.mark.parametrize(
    "build",
    [
        lambda echo: sequence("team", [echo("a.b")]),
        lambda echo: route("team", lambda m, f: "a.b", [echo("a.b")]),
        lambda echo: fanout("team", [echo("a.b")], join=echo("join")),
        lambda echo: critique("team", echo("a.b"), echo("critic"), lambda m: True),
        lambda echo: supervise("team", echo("lead"), [echo("a.b")]),
        lambda echo: sequence("te.am", [echo("a")]),
        lambda echo: compile_root(echo("a.b"), InMemorySaver(serde=checkpoint_serde())),
    ],
)
def test_actor_names_with_dots_are_refused(echo_factory, build):
    with raises(ValueError, match=r"\."):
        build(echo_factory)


def test_composite_exposes_its_children_and_watchdog_setting(echo_factory):
    a, b = echo_factory("a"), echo_factory("b")
    unsupervised = sequence("team", [a, b], watchdog=None)
    assert unsupervised.children == (a, b) and unsupervised.watchdog is None
    watchdog = Watchdog(max_attempts=1)
    assert fanout("pair", [echo_factory("x")], join=echo_factory("j")).watchdog is INHERIT
    assert supervise("crew", a, [b], watchdog=watchdog).watchdog is watchdog
