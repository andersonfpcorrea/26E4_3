from typing import Any, TypedDict

from conftest import ctx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from primitives.adapters.scripted_model import ScriptedChatModel
from primitives.gateway import ApprovalRequest, Gateway
from primitives.llm import LlmActor, approximate
from primitives.messages import Act, DataPart, Message, TextPart, data_of, new_message
from primitives.state import checkpoint_serde
from pytest import raises


def test_react_loop_calls_tool_then_answers(gw_with_query):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_deploys", "args": {"service": "orders"}, "id": "1"}],
            ),
            AIMessage(content='{"answer": "v1"}'),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="find deploys",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
    )
    out = actor.handle(
        new_message(
            task_id="t",
            sender="boss",
            recipient="change",
            act=Act.REQUEST,
            parts=[TextPart(text="what changed?")],
        ),
        ctx(gw_with_query, actor),
    )
    assert data_of(out[0]) == {"answer": "v1"}
    assert any(isinstance(m, ToolMessage) and "orders:v1" in m.content for m in model.seen[-1])


def test_undeclared_tool_is_refused(gw_with_query, effect_calls):
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "rollback", "args": {}, "id": "1"}]),
            AIMessage(content="done"),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
    )
    actor.handle(
        new_message(task_id="t", sender="boss", recipient="change", act=Act.REQUEST),
        ctx(gw_with_query, actor),
    )
    assert effect_calls == []
    assert any(
        isinstance(m, ToolMessage) and m.content.startswith("refused:") for m in model.seen[-1]
    )


def test_history_is_trimmed(gw_with_query):
    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    actor = LlmActor(
        name="a",
        instructions="x",
        model=model,
        capabilities=[],
        registry=gw_with_query.registry,
        max_context_tokens=50,
    )
    actor.handle(
        new_message(
            task_id="t",
            sender="b",
            recipient="a",
            act=Act.REQUEST,
            parts=[TextPart(text="word " * 2000)],
        ),
        ctx(gw_with_query, actor),
    )
    assert approximate(model.seen[-1]) <= 50 + 10


def _request(parts=()) -> Message:
    return new_message(task_id="t", sender="boss", recipient="change", act=Act.REQUEST, parts=parts)


def test_refusal_names_the_undeclared_tool_and_never_reaches_gateway(gw_with_query):
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "rollback", "args": {}, "id": "9"}]),
            AIMessage(content="done"),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
    )
    actor.handle(_request(), ctx(gw_with_query, actor))
    refusals = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert refusals[0].content == "refused: rollback is not declared"
    assert gw_with_query.ledger.find("t", "call:t:change:9") is None


def test_tool_call_id_becomes_gateway_call_id_and_result_is_json(gw_with_query):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_deploys", "args": {"service": "orders"}, "id": "abc"}],
            ),
            AIMessage(content="plain answer"),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
    )
    out = actor.handle(_request(), ctx(gw_with_query, actor))
    entry = gw_with_query.ledger.find("t", "call:t:change:abc")
    assert entry is not None
    assert entry.payload["result"]["value"] == ["orders:v1"]
    tool_message = next(m for m in model.seen[-1] if isinstance(m, ToolMessage))
    assert tool_message.content == '{"status": "ok", "value": ["orders:v1"], "detail": null}'
    assert out[0].act is Act.RESULT
    assert out[0].recipient == "boss"
    assert out[0].in_reply_to == out[0].causal_parent
    assert out[0].parts == (TextPart(text="plain answer"),)


def test_prompt_has_instructions_text_and_data(gw_with_query):
    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    actor = LlmActor(
        name="change",
        instructions="be terse",
        model=model,
        capabilities=[],
        registry=gw_with_query.registry,
    )
    actor.handle(
        _request([TextPart(text="hello"), DataPart(data={"service": "orders"})]),
        ctx(gw_with_query, actor),
    )
    system, human = model.seen[-1]
    assert isinstance(system, SystemMessage) and system.content == "be terse"
    assert isinstance(human, HumanMessage)
    assert human.content == 'hello\n{"service": "orders"}'


def test_max_steps_yields_error_message(gw_with_query):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_deploys", "args": {"service": "o"}, "id": "1"}],
            )
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
        max_steps=2,
    )
    out = actor.handle(_request(), ctx(gw_with_query, actor))
    assert len(model.seen) == 2
    assert out[0].act is Act.ERROR
    assert data_of(out[0]) == {"error": "max-steps"}


def test_old_tool_rounds_are_dropped(gw_with_query):
    rounds = [
        AIMessage(
            content="",
            tool_calls=[{"name": "list_deploys", "args": {"service": f"s{i}"}, "id": str(i)}],
        )
        for i in range(5)
    ]
    model = ScriptedChatModel(responses=[*rounds, AIMessage(content="done")])
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
    )
    actor.handle(_request([TextPart(text="go")]), ctx(gw_with_query, actor))
    tool_ids = [m.tool_call_id for m in model.seen[-1] if isinstance(m, ToolMessage)]
    called_ids = [c["id"] for m in model.seen[-1] if isinstance(m, AIMessage) for c in m.tool_calls]
    assert tool_ids == ["2", "3", "4"]
    assert called_ids == ["2", "3", "4"]


def test_declaring_capabilities_without_gateway_is_rejected(gw_with_query):
    actor = LlmActor(
        name="change",
        instructions="x",
        model=ScriptedChatModel(responses=[AIMessage(content="ok")]),
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
    )
    with raises(ValueError):
        actor.handle(_request(), ctx(None, actor))


def test_undeclared_registry_name_fails_at_construction(gw_with_query):
    with raises(KeyError):
        LlmActor(
            name="change",
            instructions="x",
            model=ScriptedChatModel(responses=[AIMessage(content="ok")]),
            capabilities=["missing"],
            registry=gw_with_query.registry,
        )


class _Outer(TypedDict, total=False):
    out: list[Message]


def _parent_graph(actor: LlmActor, gateway: Gateway):
    def run(state: _Outer) -> dict[str, Any]:
        return {"out": actor.handle(_request(), ctx(gateway, actor))}

    builder = StateGraph(_Outer)
    builder.add_node("run", run)
    builder.add_edge(START, "run")
    builder.add_edge("run", END)
    return builder.compile(checkpointer=InMemorySaver(serde=checkpoint_serde([ApprovalRequest])))


def test_effect_runs_once_after_approval_resume(gw_with_query, effect_calls):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "rollback", "args": {"service": "orders"}, "id": "r1"}],
            ),
            AIMessage(content='{"rolled": true}'),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["rollback"],
        registry=gw_with_query.registry,
    )
    app = _parent_graph(actor, gw_with_query)
    cfg = {"configurable": {"thread_id": "t"}}
    paused = app.invoke({}, cfg)
    request = paused["__interrupt__"][0].value.request
    assert request.id == "approval:t:change:r1"
    assert effect_calls == []
    approval = new_message(
        task_id="t",
        sender="on-call",
        recipient="change",
        act=Act.APPROVE,
        in_reply_to=request.id,
    )
    done = app.invoke(Command(resume=approval), cfg)
    assert effect_calls == [{"service": "orders"}]
    assert data_of(done["out"][0]) == {"rolled": True}
    assert len(model.seen) == 2


def test_window_keeps_task_and_whole_rounds_within_budget(gw_with_query):
    rounds = [
        AIMessage(
            content="",
            tool_calls=[{"name": "list_deploys", "args": {"service": f"{i}" * 400}, "id": f"c{i}"}],
        )
        for i in range(4)
    ]
    model = ScriptedChatModel(responses=[*rounds, AIMessage(content="done")])
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
        max_context_tokens=150,
    )
    actor.handle(_request([TextPart(text="investigate")]), ctx(gw_with_query, actor))
    assert len(model.seen) == 5
    for prompt in model.seen:
        assert isinstance(prompt[0], SystemMessage)
        assert isinstance(prompt[1], HumanMessage) and prompt[1].content == "investigate"
        called = {c["id"] for m in prompt if isinstance(m, AIMessage) for c in m.tool_calls}
        answered = {m.tool_call_id for m in prompt if isinstance(m, ToolMessage)}
        assert called == answered
        assert approximate(prompt) <= 150 + 10
    last = model.seen[-1]
    assert [m.tool_call_id for m in last if isinstance(m, ToolMessage)] == ["c3"]
    assert last[-1].content.endswith("...[truncated]")


def test_oversized_system_prompt_keeps_short_messages_unchanged(gw_with_query):
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "rollback", "args": {}, "id": "1"}]),
            AIMessage(content="done"),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="s" * 2000,
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
        max_context_tokens=5,
    )
    actor.handle(_request([TextPart(text="hi")]), ctx(gw_with_query, actor))
    for prompt in model.seen:
        assert prompt[1].content == "hi"
    tool_messages = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert [m.content for m in tool_messages] == ["refused: rollback is not declared"]


def test_oversized_tool_args_never_touch_task_or_empty_results(gw_with_query):
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_deploys", "args": {"service": "y" * 2000}, "id": "1"}],
            ),
            AIMessage(content="done"),
        ]
    )
    actor = LlmActor(
        name="change",
        instructions="x",
        model=model,
        capabilities=["list_deploys"],
        registry=gw_with_query.registry,
        max_context_tokens=100,
    )
    actor.handle(_request([TextPart(text="investigate")]), ctx(gw_with_query, actor))
    for prompt in model.seen:
        assert prompt[1].content == "investigate"
    tool_messages = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content.endswith("...[truncated]")
    assert len(tool_messages[0].content) > len("...[truncated]")


def test_task_over_budget_keeps_a_real_prefix(gw_with_query):
    task = "".join(chr(ord("a") + i % 26) for i in range(230))
    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    actor = LlmActor(
        name="change",
        instructions="s" * 2000,
        model=model,
        capabilities=[],
        registry=gw_with_query.registry,
        max_context_tokens=100,
    )
    actor.handle(_request([TextPart(text=task)]), ctx(gw_with_query, actor))
    assert model.seen[-1][1].content == task[:200] + "...[truncated]"
