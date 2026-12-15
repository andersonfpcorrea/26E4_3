"""An MCP server that lets an agent read and answer incidents through the inspection client.

The server exposes what the HTTP API and the visualizer show: recent incidents, an
incident's timeline, an SLO's error budget, the approval requests an incident waits on,
the autonomy profile, and the two answers a human gives, approve and reject, each naming
the request it answers so a retry can never answer a later one. The answers keep a human in
the loop: remote they exist only with --allow-approvals, and every call is confirmed by the
human through MCP elicitation. The knowledge base's
runbooks are read-only resources at runbook://<name>.

build_server wraps any InspectionClient. Offline the client is a bad-deploy incident played
in process up to the approval it needs, with nothing leaving the machine; remote it is the
deployed API read with the operator's AWS identity (API_URL, AWS_REGION), the same signed
client the visualizer uses. A failure of the responder reaches the agent as a tool error
carrying the client's own safe message, never a traceback or credential detail.

Run it over stdio: `python -m incident_responder.mcp_server [--offline]`.
"""

from argparse import ArgumentParser
from collections.abc import Callable, Mapping, Sequence
from json import dumps
from logging import getLogger
from os import environ
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.resources import FunctionResource
from mcp.types import ClientCapabilities, ElicitationCapability
from pydantic import AnyUrl, BaseModel, Field

from incident_responder.budget import BudgetStatus
from incident_responder.config import load_app_config, load_slos
from incident_responder.inspection import (
    MAX_LIST,
    ApprovalView,
    AutonomyView,
    Decision,
    IncidentView,
    InspectionClient,
    InspectionError,
    LocalInspection,
    PendingView,
    TimelineView,
)
from incident_responder.offline import CONFIG_ROOT, KNOWLEDGE_ROOT, alarm_message, offline_system
from incident_responder.remote import remote_client
from incident_responder.scenarios import SCENARIOS

SERVER_NAME = "incident-responder"
RUNBOOK_SCHEME = "runbook"
RUNBOOK_ROOT = KNOWLEDGE_ROOT / "runbooks"
API_URL_ENV = "API_URL"
REGION_ENV = "AWS_REGION"
OFFLINE_SCENARIO = "bad-deploy"
OFFLINE_TASK = f"offline-{OFFLINE_SCENARIO}"
OFFLINE_SLOS = "production"
DETAIL_LIMIT = 300
INTERNAL_ERROR = "internal error; see server logs"
NEEDS_CONFIRMATION = "approval requires human confirmation"
APPROVE_DESCRIPTION = (
    "Approve one pending request of an incident. Against the deployed responder this "
    "executes a real remediation (for example a production rollback). request_id must come "
    "from pending_approvals. The human operator must confirm it: the call asks them, and "
    "without their explicit confirmation it fails and nothing happens."
)
REJECT_DESCRIPTION = (
    "Reject one pending request of an incident, refusing its remediation (for example a "
    "rollback). request_id must come from pending_approvals. The human operator must "
    "confirm it: the call asks them, and without their explicit confirmation it fails and "
    "nothing happens."
)


def build_server(
    client: InspectionClient,
    *,
    runbooks: Path = RUNBOOK_ROOT,
    approvals: bool = False,
    confirm_approvals: bool = True,
) -> FastMCP:
    """The MCP server over client, with the markdown runbooks under runbooks as resources.

    Reads of things that do not exist and answers that are not the approver's to give are
    tool errors saying so, as are failures of the responder itself. approve and reject are
    registered only when approvals is set. Each asks the human through MCP elicitation,
    showing the request and its risk, and proceeds only when the answer repeats the request
    id; a client without elicitation, or a decline, cancel or wrong id, is a tool error with
    no effect. Only with confirm_approvals False (offline, where nothing real can happen)
    does a client without elicitation proceed unasked.

    The guarantee rests on the MCP client showing the elicitation to a human: a client that
    answers elicitations by itself defeats it, so enable approvals remotely only with a
    client that shows them to you.
    """
    server = FastMCP(SERVER_NAME)

    @server.tool()
    def list_incidents(limit: int = 20) -> list[IncidentView]:
        """The most recently written incidents, newest first, at most limit (1 to 100)."""
        return _guarded(lambda: client.incidents(max(1, min(limit, MAX_LIST))))

    @server.tool()
    def incident_timeline(task_id: str) -> TimelineView:
        """An incident's state and its timeline rows in order, with trace links when known."""
        found = _guarded(lambda: client.timeline(task_id))
        if found is None:
            raise ToolError(f"no incident is recorded for task {task_id}")
        return found

    @server.tool()
    def slo_status(name: str) -> BudgetStatus:
        """An SLO's error budget remaining and burn rates now."""
        found = _guarded(lambda: client.slo(name))
        if found is None:
            raise ToolError(f"no SLO is named {name}")
        return found

    @server.tool()
    def pending_approvals(task_id: str) -> list[PendingView]:
        """The approval requests an incident waits on, each with its risk; empty if none."""
        return _guarded(lambda: client.pending(task_id))

    @server.tool()
    def autonomy_profile() -> AutonomyView:
        """The autonomy profile in force and the outcome it gives each risk level."""
        return _guarded(client.autonomy)

    if approvals:

        @server.tool(description=APPROVE_DESCRIPTION)
        async def approve(task_id: str, request_id: str, ctx: Context) -> ApprovalView:
            return await _answer(
                client, ctx, task_id, request_id, "approve", confirm=confirm_approvals
            )

        @server.tool(description=REJECT_DESCRIPTION)
        async def reject(task_id: str, request_id: str, ctx: Context) -> ApprovalView:
            return await _answer(
                client, ctx, task_id, request_id, "reject", confirm=confirm_approvals
            )

    for path in sorted(runbooks.glob("*.md")):
        server.add_resource(_runbook_resource(path))
    return server


def offline_client() -> InspectionClient:
    """A client over the bad-deploy incident played in process up to its approval request.

    Scripted models, in-memory stores and a simulated world: nothing leaves this machine.
    """
    scenario = SCENARIOS[OFFLINE_SCENARIO]
    system, _ = offline_system(
        OFFLINE_SCENARIO,
        load_app_config(CONFIG_ROOT / "app.yaml"),
        slos=load_slos(CONFIG_ROOT / "slos.yaml", OFFLINE_SLOS),
        knowledge_root=KNOWLEDGE_ROOT,
        clock=lambda: scenario.alarm_at,
    )
    system.runtime.submit(alarm_message(scenario, OFFLINE_TASK))
    return LocalInspection(system)


def client_from(offline: bool, env: Mapping[str, str]) -> InspectionClient:
    """The offline client, or the deployed API's signed client for the API_URL env names.

    ValueError when remote mode has no API_URL or no usable AWS credentials.
    """
    if offline:
        return offline_client()
    url = env.get(API_URL_ENV)
    if not url:
        raise ValueError(f"remote mode needs {API_URL_ENV}: the api Function URL")
    return remote_client(url, region=env.get(REGION_ENV) or None)


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] = environ) -> int:
    """Serve over stdio; 2 when remote mode cannot be set up."""
    parser = ArgumentParser(prog="incident_responder.mcp_server", description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="serve the bad-deploy incident played in process"
    )
    parser.add_argument(
        "--allow-approvals",
        action="store_true",
        help="remote mode: also register approve and reject, which ask you to confirm each call",
    )
    args = parser.parse_args(argv)
    try:
        client = client_from(args.offline, env)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    build_server(
        client, approvals=args.offline or args.allow_approvals, confirm_approvals=not args.offline
    ).run("stdio")
    return 0


def _guarded[T](call: Callable[[], T]) -> T:
    """call's result; failures become tool errors that carry no traceback or credentials.

    An InspectionError keeps its own safe message; anything else is reported by a generic
    message and logged by type alone.
    """
    try:
        return call()
    except InspectionError as error:
        raise ToolError(str(error)) from error
    except ToolError:
        raise
    except Exception as error:
        getLogger(__name__).error("unexpected %s in a tool", type(error).__name__)
        raise ToolError(INTERNAL_ERROR) from None


class _Confirmation(BaseModel):
    """The human's confirmation: the id of the request being answered, typed back."""

    request_id: str = Field(description="Type the request id shown above to confirm")


def _supports_elicitation(ctx: Context) -> bool:
    """Whether the connected client can ask its human a question."""
    return ctx.session.check_client_capability(
        ClientCapabilities(elicitation=ElicitationCapability())
    )


def _safe(value: Any) -> str:
    """value JSON-encoded, stripped of control characters and truncated for a prompt."""
    text = dumps(value, default=str, ensure_ascii=True)
    clean = "".join(" " if ord(char) < 32 or ord(char) == 127 else char for char in text)
    return clean if len(clean) <= DETAIL_LIMIT else clean[:DETAIL_LIMIT] + "..."


def _prompt(request: PendingView, decision: Decision) -> str:
    """The confirmation prompt: trusted facts first, then the agent-supplied details marked.

    The decision, incident, request id and risk come from the responder; the capability and
    args come from the requesting agent, so they are encoded and bounded, and labelled
    untrusted, to keep them from posing as instructions.
    """
    return (
        f"{decision.upper()} request {request.request_id} on incident {request.task_id}. "
        f"Risk level {request.level}, score {request.score}, outcome {request.outcome}. "
        f"Agent-supplied details (untrusted): capability {_safe(request.capability)}, "
        f"args {_safe(request.args)}. "
        f"Type the request id {request.request_id} to confirm."
    )


async def _confirmed(ctx: Context, request: PendingView, decision: Decision) -> bool:
    """Whether the human explicitly confirmed answering request, typing back its id."""
    try:
        result = await ctx.elicit(_prompt(request, decision), _Confirmation)
    except Exception:
        return False
    return result.action == "accept" and result.data.request_id == request.request_id


async def _answer(
    client: InspectionClient,
    ctx: Context,
    task_id: str,
    request_id: str,
    decision: Decision,
    *,
    confirm: bool,
) -> ApprovalView:
    """The outcome of answering request_id on the task, after the human confirms it.

    approve is called only for a request seen pending in this call and confirmed (or, with
    confirm False and a client that cannot ask, offline). A request not pending gets a
    read-only lookup of its recorded outcome, which needs no confirmation; with none
    recorded it is a tool error. Every refusal has no effect.
    """
    waiting = next(
        (r for r in _guarded(lambda: client.pending(task_id)) if r.request_id == request_id),
        None,
    )
    if waiting is None:
        recorded = _guarded(lambda: client.answered(task_id, request_id))
        if recorded is None:
            raise ToolError(
                f"request {request_id} is not pending on task {task_id}; "
                "list pending_approvals for its request ids"
            )
        return recorded
    if _supports_elicitation(ctx):
        if not await _confirmed(ctx, waiting, decision):
            raise ToolError(NEEDS_CONFIRMATION)
    elif confirm:
        raise ToolError(NEEDS_CONFIRMATION)
    done = _guarded(lambda: client.approve(task_id, request_id, decision))
    if done is None:
        raise ToolError(f"request {request_id} is not pending for you on task {task_id}")
    return done


def _runbook_resource(path: Path) -> FunctionResource:
    """The read-only text resource runbook://<stem> serving the markdown file at path."""
    return FunctionResource(
        uri=AnyUrl(f"{RUNBOOK_SCHEME}://{path.stem}"),
        name=path.stem,
        description=f"Runbook {path.stem}",
        mime_type="text/markdown",
        fn=path.read_text,
    )


if __name__ == "__main__":
    raise SystemExit(main())
