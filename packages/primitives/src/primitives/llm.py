from collections.abc import Callable, Sequence
from json import dumps, loads
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import InjectedToolCallId, StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pydantic import BaseModel, create_model

from primitives.actors import ActorContext
from primitives.capabilities import Capability, CapabilityRegistry
from primitives.messages import Act, DataPart, Message, Part, TextPart, new_message

KEPT_TOOL_ROUNDS = 3
TRUNCATED = "...[truncated]"
TASK_FLOOR = 200
RESULT_FLOOR = 40


class _ReactState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    exhausted: bool


def approximate(messages: Sequence[BaseMessage]) -> int:
    """Estimate the token count of messages as their character count divided by four.

    Text content and requested tool calls both count, rounded up, so the estimate never
    reports an empty budget for a non-empty history.
    """
    characters = 0
    for message in messages:
        characters += len(message.text)
        if isinstance(message, AIMessage) and message.tool_calls:
            characters += len(dumps(message.tool_calls, default=str))
    return -(-characters // 4)


class LlmActor:
    """Actor whose behavior is a ReAct loop of a chat model over its declared capabilities.

    Each declared capability is exposed to the model as a tool of the same name and argument
    schema; tool executions go through the gateway, so policy, approvals and idempotency apply
    exactly as for any other actor. The gateway call_id is derived from the model's tool call
    id, which keeps effects idempotent when the surrounding graph re-executes after resume.
    Tool calls naming an undeclared capability are refused without reaching the gateway.
    The loop runs as a private LangGraph subgraph inside the caller's node, so the caller's
    checkpointer persists it and gateway interrupts pause the caller's run.
    """

    def __init__(
        self,
        *,
        name: str,
        instructions: str,
        model: BaseChatModel,
        capabilities: Sequence[str],
        registry: CapabilityRegistry,
        max_context_tokens: int = 6000,
        max_steps: int = 8,
    ) -> None:
        self.name = name
        self.capabilities = tuple(capabilities)
        self._instructions = instructions
        self._model = model
        self._declared: dict[str, Capability] = {}
        for capability_name in self.capabilities:
            declared = registry.get(capability_name)
            if declared is None:
                raise KeyError(f"actor {name} declares unknown capability {capability_name}")
            self._declared[capability_name] = declared
        self._schemas = {
            capability_name: _tool_schema(declared)
            for capability_name, declared in self._declared.items()
        }
        self._max_context_tokens = max_context_tokens
        self._max_steps = max_steps

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Run the ReAct loop on message and reply to its sender with the final answer.

        The reply is a result whose data is the model's final answer when that answer is a
        JSON object, and whose text is the answer otherwise; exceeding max_steps model calls
        yields an error reply instead.
        """
        if self.capabilities and not context.governed:
            raise ValueError(f"actor {self.name} declares capabilities but has no gateway")
        tools = [self._tool(name, context) for name in self.capabilities]
        graph = self._graph(tools)
        final = graph.invoke(
            {
                "messages": [
                    SystemMessage(content=self._instructions),
                    HumanMessage(content=_prompt(message)),
                ],
                "steps": 0,
                "exhausted": False,
            },
            {"recursion_limit": 2 * self._max_steps + 2},
        )
        if final.get("exhausted"):
            return [self._reply(message, Act.ERROR, DataPart(data={"error": "max-steps"}))]
        return [self._reply(message, Act.RESULT, _answer(final["messages"][-1]))]

    def _graph(self, tools: list[StructuredTool]) -> CompiledStateGraph:
        """Compile the ReAct subgraph over the tools of this invocation."""
        bound = self._model.bind_tools(tools) if tools else self._model

        def agent(state: _ReactState) -> dict[str, Any]:
            steps = state.get("steps", 0)
            if steps >= self._max_steps:
                return {"exhausted": True}
            reply = bound.invoke(_window(state["messages"], self._max_context_tokens))
            return {"messages": [reply], "steps": steps + 1}

        def route(state: _ReactState) -> str:
            return END if state.get("exhausted") else tools_condition(state)

        builder = StateGraph(_ReactState)
        builder.add_node("agent", agent)
        builder.add_node("tools", ToolNode(tools, wrap_tool_call=_refuse_undeclared))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")
        return builder.compile()

    def _tool(self, name: str, context: ActorContext) -> StructuredTool:
        """Expose one declared capability as a tool that invokes it through the gateway."""
        return StructuredTool.from_function(
            func=self._invoker(context, name),
            name=name,
            description=self._declared[name].description,
            args_schema=self._schemas[name],
        )

    def _invoker(self, context: ActorContext, name: str) -> Callable[..., str]:
        """Function performing the governed call for one tool and rendering the result as JSON.

        The model's tool call id keys the call, so a re-executed loop hits the same records.
        """

        def invoke(tool_call_id: str, **args: Any) -> str:
            result = context.call(name, args, key=tool_call_id)
            return dumps(result.model_dump(mode="json", include={"status", "value", "detail"}))

        return invoke

    def _reply(self, inbound: Message, act: Act, part: Part) -> Message:
        """Message from this actor answering inbound."""
        return new_message(
            task_id=inbound.task_id,
            sender=self.name,
            recipient=inbound.sender,
            act=act,
            parts=[part],
            in_reply_to=inbound.id,
            causal_parent=inbound.id,
        )


def _tool_schema(capability: Capability) -> type[BaseModel]:
    """Capability input model extended with the injected tool call id.

    The model never sees the injected field, so its tool schema equals the capability's.
    """
    return create_model(
        capability.input_model.__name__,
        __base__=capability.input_model,
        tool_call_id=(Annotated[str, InjectedToolCallId], ...),
    )


def _window(messages: Sequence[BaseMessage], budget: int) -> list[BaseMessage]:
    """History shown to the model, estimated by approximate to fit within budget tokens.

    The system prompt and the task's human message always open the window. After them come
    the most recent tool rounds, each an AI tool request with its tool results, so every
    shown request keeps its results; at most KEPT_TOOL_ROUNDS rounds are shown and whole
    rounds are dropped oldest first while over budget, always keeping the newest one. While
    still over budget, tool results are truncated newest first, each keeping at least
    RESULT_FLOOR characters. The task is shortened only when the system prompt and the task
    alone exceed the budget, and then keeps the longest prefix that fits, never fewer than
    TASK_FLOOR characters. The system prompt and tool call arguments are never shortened, so
    the window is best-effort: it may exceed the budget rather than lose the task.
    """
    head = list(messages[:2])
    rounds = _rounds(messages[2:])[-KEPT_TOOL_ROUNDS:]
    while len(rounds) > 1 and approximate(head + [m for r in rounds for m in r]) > budget:
        rounds = rounds[1:]
    tail = [m for r in rounds for m in r]
    results = [i for i, m in enumerate(tail) if isinstance(m, ToolMessage)]
    for index in reversed(results):
        excess = approximate(head + tail) - budget
        if excess <= 0:
            break
        tail[index] = _truncated(tail[index], excess, RESULT_FLOOR)
    task_excess = approximate(head) - budget
    if len(head) == 2 and task_excess > 0:
        head[1] = _truncated(head[1], task_excess, TASK_FLOOR)
    return head + tail


def _rounds(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """Group a history tail into rounds, each opened by an AI message."""
    rounds: list[list[BaseMessage]] = []
    for message in messages:
        if isinstance(message, AIMessage) or not rounds:
            rounds.append([message])
        else:
            rounds[-1].append(message)
    return rounds


def _truncated(message: BaseMessage, excess_tokens: int, floor: int) -> BaseMessage:
    """Copy of message shortened by about excess_tokens, keeping at least floor characters.

    The kept prefix is followed by the TRUNCATED marker. A message that would not get
    shorter is returned unchanged, so truncation never lengthens or empties a message.
    """
    text = message.text
    keep = max(len(text) - excess_tokens * 4 - len(TRUNCATED), floor)
    if keep + len(TRUNCATED) >= len(text):
        return message
    return message.model_copy(update={"content": text[:keep] + TRUNCATED})


def _refuse_undeclared(
    request: ToolCallRequest, execute: Callable[[ToolCallRequest], ToolMessage | Command]
) -> ToolMessage | Command:
    """Answer a call to a tool outside the declared set with a refusal instead of executing it."""
    if request.tool is None:
        call = request.tool_call
        return ToolMessage(
            content=f"refused: {call['name']} is not declared",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )
    return execute(request)


def _prompt(message: Message) -> str:
    """Render the inbound message as model input: its text followed by its data as JSON."""
    lines = [part.text for part in message.parts if isinstance(part, TextPart)]
    lines += [dumps(part.data) for part in message.parts if isinstance(part, DataPart)]
    return "\n".join(lines)


def _answer(final: BaseMessage) -> Part:
    """Final model output as a data part when it is a JSON object, otherwise as text."""
    text = final.text
    try:
        parsed = loads(text)
    except ValueError:
        return TextPart(text=text)
    if isinstance(parsed, dict):
        return DataPart(data=parsed)
    return TextPart(text=text)
