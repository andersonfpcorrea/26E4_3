"""The events analyst as a Strands agent served over A2A: the second framework of the comparison.

The LangGraph events analyst runs in-process as an LlmActor; this one is the same specialist
built with Strands and deployed on its own, behind an IAM-authenticated Lambda Function URL
through the Lambda Web Adapter. Both share the events-analyst prompt and hold the same query
capabilities, bound here to a World: the deployed orders service in AWS, a simulation in
tests. Only queries are ever exposed as tools, so the peer can look but never act.

Each A2A `message/send` runs a fresh agent for at most MAX_TURNS model calls, like the local
twin's step budget. Its final answer must honour the analyst claims contract the collector
applies to local answers: a JSON object with a `claims` list that is empty or holds at least
one valid claim. A conforming answer is returned unchanged as one A2A data artifact of a
completed task, so the collector parses remote and local claims with the same rules; anything
else fails the task with a data part naming the reason, `invalid-claims`, `max-steps` or
`agent-failed`.

Every tool run is traced in the format primitives_aws.a2a owns, up to one total cap of
MAX_TURNS times the number of tools (shared by all tools, not per tool), and the trace goes
back as a second data artifact named TRACE, on failure too, so the calling actor can report
what the peer looked at to the incident's Ledger.
"""

from collections.abc import Callable, Mapping, Sequence
from json import JSONDecoder, dumps
from logging import getLogger
from os import environ
from pathlib import Path
from re import DOTALL
from re import compile as pattern
from time import time
from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import DataPart, InvalidParamsError, Part, TextPart, UnsupportedOperationError
from a2a.utils import new_task
from a2a.utils.errors import ServerError
from primitives.adapters.memory import HashingEmbedder, InMemoryKnowledge
from primitives.capabilities import Capability, CapabilityRegistry, Mode
from primitives_aws.a2a import TRACE, TRACE_KEY, trace_entry
from pydantic import ValidationError
from starlette.applications import Starlette
from strands import Agent
from strands.models.bedrock import BedrockModel
from strands.models.model import Model
from strands.multiagent.a2a import A2AServer
from strands.tools.tools import PythonAgentTool
from strands.types.event_loop import StopReason
from strands.types.tools import ToolResult, ToolUse

from incident_responder.autonomy import AutonomyState
from incident_responder.aws.env import (
    ANALYST_URL,
    DEFAULT_REGION,
    FLAGS_PARAMETER,
    ORDERS_ALIAS,
    ORDERS_FUNCTION,
    ORDERS_LOG_GROUP,
    REGION,
    SLO_PROFILE,
    SLOS_PATH,
    app_config,
    missing,
    orders_world,
)
from incident_responder.capabilities import build_registry
from incident_responder.claims import parse_claims
from incident_responder.config import load_slos
from incident_responder.specialists import analyst_brief

ANALYST = "events-analyst"
DESCRIPTION = (
    "Events analyst of the incident responder: reads the orders service's wide events and "
    "answers claims about the cause of an SLO burn."
)
MAX_TURNS = 8
TEMPERATURE = 0.0
MAX_TOKENS = 1024
TURN_LIMIT: StopReason = "limit_turns"
REQUIRED_ENV = (SLOS_PATH, ORDERS_LOG_GROUP, ORDERS_FUNCTION, ORDERS_ALIAS, FLAGS_PARAMETER)

INSTRUCTIONS, CAPABILITIES = analyst_brief("events")

_log = getLogger(__name__)


def analyst_tools(
    registry: CapabilityRegistry,
    names: Sequence[str] = CAPABILITIES,
    trace: list[dict[str, str]] | None = None,
) -> list[PythonAgentTool]:
    """Strands tools running the named query capabilities of registry directly.

    A tool validates its input against the capability's input model and answers what the
    gateway answers a local actor, `{"status", "value", "detail"}` as JSON, with an error
    status for invalid input or a failing handler. Each run is appended to trace as a
    trace_entry while trace holds fewer than MAX_TURNS * len(names) entries: one cap shared
    by all the tools, not a cap per tool. An unknown name
    raises KeyError and an effect raises ValueError: the peer runs outside the gateway, so
    it may hold queries only.
    """
    kept = trace if trace is not None else []
    cap = MAX_TURNS * len(names)
    tools = []
    for name in names:
        declared = registry.get(name)
        if declared is None:
            raise KeyError(f"unknown capability {name}")
        if declared.mode is not Mode.QUERY:
            raise ValueError(f"the remote analyst cannot hold effect {name}")
        tools.append(_tool(declared, kept, cap))
    return tools


def analyst_agent(
    *, model: Model, registry: CapabilityRegistry, trace: list[dict[str, str]] | None = None
) -> Agent:
    """A fresh Strands events analyst over model with the events queries of registry.

    Its tool runs are traced into trace when one is given.
    """
    return Agent(
        name=ANALYST,
        description=DESCRIPTION,
        model=model,
        system_prompt=INSTRUCTIONS,
        tools=analyst_tools(registry, trace=trace),
        callback_handler=None,
    )


class ClaimsExecutor(AgentExecutor):
    """A2A executor running one fresh analyst per request and answering validated claims.

    models gives each run's model and registry the capabilities its tools run. The prompt is
    the request's text parts followed by its data parts as JSON, as the local twin renders a
    message. The run's trace is added as the TRACE artifact before the task completes or
    fails. Cancelling is not supported: a run is bounded by MAX_TURNS.
    """

    def __init__(self, models: Callable[[], Model], registry: CapabilityRegistry) -> None:
        """Run each request on a model models makes, with tools over registry's queries."""
        self._models = models
        self._registry = registry

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Run the analyst on the request and complete the task with its claims, or fail it."""
        message = context.message
        if message is None:
            raise ServerError(error=InvalidParamsError(message="no message to answer"))
        task = context.current_task
        if task is None:
            task = new_task(message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        trace: list[dict[str, str]] = []
        try:
            agent = analyst_agent(model=self._models(), registry=self._registry, trace=trace)
            result = await agent.invoke_async(_prompt(message.parts), limits={"turns": MAX_TURNS})
        except Exception:
            _log.exception("events analyst run failed")
            await _fail(updater, "agent-failed", trace)
            return
        if result.stop_reason == TURN_LIMIT:
            await _fail(updater, "max-steps", trace)
            return
        payload = claims_answer(str(result))
        if payload is None:
            await _fail(updater, "invalid-claims", trace)
            return
        await updater.add_artifact([Part(root=DataPart(data=payload))], name="claims")
        await _trace(updater, trace)
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Refuse to cancel: runs are short and bounded."""
        raise ServerError(error=UnsupportedOperationError())


_THINKING = pattern(r"<thinking>.*?</thinking>", DOTALL)


def claims_answer(text: str) -> dict[str, Any] | None:
    """The analyst's final text as a claims payload, or None when it breaks the contract.

    The contract is the collector's: a JSON object whose `claims` list is empty or holds at
    least one claim parse_claims keeps. The payload is returned unchanged, entries the
    collector will drop included, so remote and local answers are parsed alike.
    """
    parsed = _first_object(_THINKING.sub("", text))
    if parsed is None or not isinstance(parsed.get("claims"), list):
        return None
    if parsed["claims"] and not parse_claims(ANALYST, parsed):
        return None
    return parsed


def _first_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in text, skipping prose or a code fence around it; None if none."""
    decoder = JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    return None


def create_app(
    *,
    models: Callable[[], Model],
    registry: CapabilityRegistry,
    http_url: str | None = None,
) -> Starlette:
    """The A2A application serving the events analyst at the root path.

    models gives the model of each fresh agent; registry holds the capabilities its tools
    run. The agent card, built by the Strands A2AServer from the agent's tools, advertises
    http_url, the public URL of the deployment. Tasks are kept in memory for the life of the
    process, as a blocking request needs them only until it is answered.
    """

    def agents(context_id: str) -> Agent:
        return analyst_agent(model=models(), registry=registry)

    card = A2AServer(agent_factory=agents, http_url=http_url, serve_at_root=True)
    handler = DefaultRequestHandler(
        agent_executor=ClaimsExecutor(models, registry), task_store=InMemoryTaskStore()
    )
    return A2AStarletteApplication(agent_card=card.public_agent_card, http_handler=handler).build()


def app_from(env: Mapping[str, str]) -> Starlette:
    """The deployed analyst wired from env: the orders World, its SLOs and a Bedrock model.

    SLOS_PATH, ORDERS_LOG_GROUP, ORDERS_FUNCTION, ORDERS_ALIAS and FLAGS_PARAMETER are
    required; missing ones raise one ValueError naming them all. SLO_PROFILE, APP_CONFIG_PATH
    and MODEL_IDS choose the SLO window and the events-analyst model id as for the worker,
    AWS_REGION the region and ANALYST_URL the URL the agent card advertises. The registry is
    built with an empty in-memory corpus, since the analyst holds no knowledge query.
    """
    missing(env, REQUIRED_ENV)
    region = env.get(REGION) or DEFAULT_REGION
    slos = load_slos(Path(env[SLOS_PATH]), env.get(SLO_PROFILE) or None)
    registry = build_registry(
        world=orders_world(env, slos, time),
        knowledge=InMemoryKnowledge(HashingEmbedder()),
        slos=slos,
        autonomy=AutonomyState("cautious"),
        clock=time,
    )
    model = BedrockModel(
        model_id=app_config(env).models[ANALYST],
        region_name=region,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    return create_app(
        models=lambda: model,
        registry=registry.subset(CAPABILITIES),
        http_url=env.get(ANALYST_URL) or None,
    )


def app() -> Starlette:
    """The deployed analyst from the process environment.

    Run it with `uvicorn --factory incident_responder.aws.analyst_server:app` behind the
    Lambda Web Adapter.
    """
    return app_from(environ)


def _tool(capability: Capability, trace: list[dict[str, str]], cap: int) -> PythonAgentTool:
    """The Strands tool running one query capability, tracing each run into trace up to cap."""

    def run(tool_use: ToolUse, **_: Any) -> ToolResult:
        try:
            parsed = capability.input_model.model_validate(tool_use["input"])
        except ValidationError as error:
            body = {"status": "error", "value": None, "detail": str(error)}
        else:
            try:
                body = {"status": "ok", "value": capability.handler(parsed), "detail": None}
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
                body = {"status": "error", "value": None, "detail": detail}
        if len(trace) < cap:
            trace.append(
                trace_entry(capability.name, tool_use["input"], body["status"], body["value"])
            )
        return _result(tool_use, "success" if body["status"] == "ok" else "error", body)

    spec = {
        "name": capability.name,
        "description": capability.description,
        "inputSchema": {"json": capability.input_model.model_json_schema()},
    }
    return PythonAgentTool(capability.name, spec, run)


def _result(tool_use: ToolUse, status: str, body: dict[str, Any]) -> ToolResult:
    """The tool result answering tool_use with body as JSON text."""
    return {
        "toolUseId": tool_use["toolUseId"],
        "status": status,
        "content": [{"text": dumps(body)}],
    }


def _prompt(parts: Sequence[Part]) -> str:
    """The request as model input: its text parts, then each data part as JSON."""
    lines = [part.root.text for part in parts if isinstance(part.root, TextPart)]
    lines += [dumps(part.root.data) for part in parts if isinstance(part.root, DataPart)]
    return "\n".join(lines)


async def _trace(updater: TaskUpdater, trace: list[dict[str, str]]) -> None:
    """Add the run's trace as the TRACE artifact."""
    await updater.add_artifact([Part(root=DataPart(data={TRACE_KEY: trace}))], name=TRACE)


async def _fail(updater: TaskUpdater, reason: str, trace: list[dict[str, str]]) -> None:
    """Add the run's trace, then fail the task with a data part naming reason."""
    await _trace(updater, trace)
    await updater.failed(
        message=updater.new_agent_message(parts=[Part(root=DataPart(data={"error": reason}))])
    )
