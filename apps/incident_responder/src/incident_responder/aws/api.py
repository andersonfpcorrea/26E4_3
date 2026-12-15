"""The HTTP door of the deployed responder: LangServe for submissions, plus a read-only view.

The api Lambda sits behind a Function URL with AWS_IAM auth, and the Lambda Web Adapter
forwards the request context, the caller's IAM identity included, in the
`x-amzn-request-context` header. Only that identity is trusted. Reading incidents,
timelines, pending requests, SLOs and the autonomy profile needs a caller identity;
everything that changes an incident, which is every LangServe endpoint under /incident and
the approve route, needs that identity to be on the approver allowlist, which maps each IAM
ARN to the human actor it speaks for. Messages are submitted as that actor whatever the
body says, so nothing reaches the runtime under an identity the caller does not hold. The
playground, the log and event streams, feedback and public trace links are not served, and
the OpenAPI document only to identified callers.

Ruling P4-R20: the identity header is trustworthy only because the function cannot be
invoked except through its Function URL. Every lambda:InvokeFunction grant on the api
function must carry the condition lambda:InvokedViaFunctionUrl = true, and the function must
have no other direct-invoke grant and no trigger that passes it events; anyone who could
invoke it directly could write the header and speak as any approver.

Ids a caller chooses are scoped to the caller: a message submitted with id <given> is
recorded as http:msg:<actor>:<given>, and an answer from the approve route as
http:approve:<actor>:<request id>. Approver actor names hold no colon, so neither another
approver nor another door (telegram:, eventbridge:, or the core's reserved prefixes) can
have its ids claimed in advance, while a retry with the same given id stays idempotent.

Submissions run through the same Worker the SQS worker uses, so they adopt the recorded
autonomy, run inline (P4-R2) and deliver what the runtime owes through the Telegram port
once, as well as returning it to the caller.
"""

from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from functools import cache
from json import loads
from os import environ
from threading import Lock
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.runnables.config import run_in_executor
from langserve import add_routes
from primitives.ledger import LedgerStore
from primitives.messages import Act, Message, Part, message_id, new_message
from pydantic import BaseModel, ConfigDict, Field, field_validator

from incident_responder.aws.ingress import RECIPIENT
from incident_responder.aws.worker import SCAN_LIMIT, Worker, build_worker
from incident_responder.incidents import recorded_autonomy, reserved_task
from incident_responder.inspection import (
    MAX_LIST,
    ApprovalView,
    AutonomyView,
    IncidentView,
    PendingView,
    TimelineView,
    answered_view,
    approval_reply,
    autonomy_view,
    decision_of,
    incident_views,
    pending_views,
    slo_status,
    timeline_view,
)
from incident_responder.timeline import timeline
from incident_responder.tracing import PROJECT_ENV, PROJECT_URL_ENV

IDENTITY_HEADER = "x-amzn-request-context"
APPROVERS_ENV = "API_APPROVERS"
APPROVER_KEY = "approver"
SOURCE = "http"
SUBMITTED = "msg"
ANSWERED = "approve"

_ENDPOINTS = ("invoke", "batch", "stream", "input_schema", "output_schema")


class IncidentInput(BaseModel):
    """A message for an incident as an HTTP caller may send it; the sender is never taken.

    The id makes retries idempotent and defaults to a fresh one; it is recorded scoped to
    the submitting approver (see scoped_id). The recipient defaults to the incident root.
    A task id the worker reserves for its own records (see reserved_task) is refused.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    id: str | None = Field(default=None, min_length=1)
    recipient: str = RECIPIENT
    act: Act = Act.REQUEST
    parts: tuple[Part, ...] = ()
    in_reply_to: str | None = None

    @field_validator("task_id")
    @classmethod
    def _not_reserved(cls, task_id: str) -> str:
        if reserved_task(task_id):
            raise ValueError(f"task id {task_id} is reserved")
        return task_id


class ApprovalInput(BaseModel):
    """The answer to one named approval request.

    The request id is required, so an answer, or a retry of it after a timeout, can only
    ever reach the request the caller saw, never a later one pending on the same task.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    decision: Literal["approve", "reject"] = "approve"


class IncidentRunnable(Runnable[IncidentInput, dict[str, Any]]):
    """runtime.submit as a Runnable, submitting as the approver the config names.

    The approver comes from `configurable.approver`, which only the server sets; without
    one, nothing is submitted. invoke returns the SubmitResult as JSON; stream yields the
    timeline rows the submission recorded on the task it was routed to, once it has
    settled. A batch is not atomic: each input is submitted on its own, so some may be
    accepted while others fail. Submissions are serialized, since the Worker keeps the
    autonomy in force in memory.
    """

    def __init__(self, worker: Callable[[], Worker]) -> None:
        """Submit through the Worker worker returns, asked for it on each submission."""
        self._worker = worker
        self._lock = Lock()

    @property
    def InputType(self) -> type[IncidentInput]:
        """The message shape HTTP callers send."""
        return IncidentInput

    @property
    def OutputType(self) -> type[dict[str, Any]]:
        """A SubmitResult as JSON, or one timeline row as JSON when streamed."""
        return dict[str, Any]

    def submit(self, message: Message) -> dict[str, Any]:
        """Submit a message the server built and return the SubmitResult as JSON."""
        with self._lock:
            result = self._worker().submit(message)
        return result.model_dump(mode="json")

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Submit input as the configured approver and return the SubmitResult as JSON."""
        return self.submit(_message(input, _configured_approver(config)))

    def stream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[dict[str, Any]]:
        """Submit input as the configured approver and yield the timeline rows it recorded."""
        yield from self._rows(input, config)

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        """stream, run off the event loop since a submission blocks until it settles."""
        for row in await run_in_executor(config, self._rows, input, config):
            yield row

    def _rows(self, input: Any, config: RunnableConfig | None) -> list[dict[str, Any]]:
        """Submit input and return the timeline rows recorded after the task's last entry."""
        message = _message(input, _configured_approver(config))
        worker = self._worker()
        ledger = worker.system.ledger
        with self._lock:
            routed = worker.route(message)
            before = _last_seq(ledger, routed.task_id)
            worker.submit(routed)
        return [
            row.model_dump(mode="json")
            for row in timeline(ledger, routed.task_id)
            if row.seq > before
        ]


class Caller(BaseModel, frozen=True):
    """The IAM principal a request was signed by, as the Function URL authenticated it."""

    arn: str


def scoped_id(actor: str, given: str) -> str:
    """The id a message an approver submitted with id given is recorded under."""
    return message_id(SOURCE, f"{SUBMITTED}:{actor}:{given}")


def caller_of(request: Request) -> Caller:
    """The authenticated caller of request, or 403 when the request context names none."""
    raw = request.headers.get(IDENTITY_HEADER)
    try:
        context = loads(raw) if raw is not None else None
    except ValueError:
        context = None
    arn = _path(context, "authorizer", "iam", "userArn")
    if not isinstance(arn, str) or not arn:
        raise HTTPException(status_code=403, detail="no caller identity")
    return Caller(arn=arn)


def create_app(
    system_factory: Callable[[], Worker],
    *,
    approvers: Mapping[str, str],
    scan_limit: int = SCAN_LIMIT,
    trace_project: str | None = None,
    trace_project_url: str | None = None,
) -> FastAPI:
    """The HTTP API over the Worker system_factory builds, approvers mapping ARN to actor.

    The Worker is built on the first request that needs it and kept; a failed build is
    retried on the next. Routes: LangServe invoke, batch and stream under /incident; GET
    /incidents (the most recently written incidents, `limit` from 1 to 100, scan_limit by
    default), GET /incidents/{task_id}/timeline, GET /incidents/{task_id}/pending, GET
    /slo/{name}, GET /autonomy, POST /incidents/{task_id}/approve and GET /openapi.json; the
    read routes serve the views incident_responder.inspection defines. An actor name
    holding a colon raises ValueError, since it would make scoped ids ambiguous. When
    trace_project_url (the project's LangSmith page) or trace_project (its name) is given,
    the timeline response links each trace id its rows carry, preferring the URL.
    """
    allowlist = dict(approvers)
    if any(":" in actor for actor in allowlist.values()):
        raise ValueError("approver actor names must not contain a colon")
    worker = cache(system_factory)
    runnable = IncidentRunnable(worker)

    def approver_of(request: Request) -> str:
        actor = allowlist.get(caller_of(request).arn)
        if actor is None:
            raise HTTPException(status_code=403, detail="caller is not an approver")
        return actor

    def configure(config: dict[str, Any], request: Request) -> dict[str, Any]:
        return {**config, "configurable": {APPROVER_KEY: approver_of(request)}}

    app = FastAPI(title="incident responder", docs_url=None, redoc_url=None, openapi_url=None)
    add_routes(
        app,
        runnable,
        path="/incident",
        config_keys=("configurable",),
        per_req_config_modifier=configure,
        enabled_endpoints=list(_ENDPOINTS),
        enable_feedback_endpoint=False,
        enable_public_trace_link_endpoint=False,
        dependencies=[Depends(approver_of)],
    )

    @app.get("/openapi.json", dependencies=[Depends(caller_of)], include_in_schema=False)
    def openapi_document() -> dict[str, Any]:
        """The OpenAPI document of this API, for identified callers only."""
        return app.openapi()

    @app.get("/incidents", dependencies=[Depends(caller_of)])
    def list_incidents(
        limit: Annotated[int, Query(ge=1, le=MAX_LIST)] = min(scan_limit, MAX_LIST),
    ) -> list[IncidentView]:
        """The most recently written incidents with their state, newest first."""
        return incident_views(worker().system.ledger, limit)

    @app.get("/incidents/{task_id}/timeline", dependencies=[Depends(caller_of)])
    def incident_timeline(task_id: str) -> TimelineView:
        """The task's timeline, projected from the Ledger; 404 when nothing is recorded."""
        view = timeline_view(worker().system, task_id, trace_project, trace_project_url)
        if view is None:
            raise HTTPException(status_code=404, detail="unknown task")
        return view

    @app.get("/incidents/{task_id}/pending", dependencies=[Depends(caller_of)])
    def incident_pending(task_id: str) -> list[PendingView]:
        """The approval requests the task waits on now, with their risk; empty for none."""
        return pending_views(worker().system, task_id)

    @app.get("/slo/{name}", dependencies=[Depends(caller_of)])
    def slo(name: str) -> dict[str, Any]:
        """The SLO's error budget and burn rates now; 404 when no SLO has that name."""
        status = slo_status(worker().system, name)
        if status is None:
            raise HTTPException(status_code=404, detail="unknown SLO")
        return status

    @app.get("/autonomy", dependencies=[Depends(caller_of)])
    def autonomy() -> AutonomyView:
        """The autonomy profile the Ledger records as in force, else the one configured.

        Read from the operator task without adopting it, so a read never changes the
        profile the Worker applies; the Worker adopts it before its next submission.
        """
        system = worker().system
        return autonomy_view(recorded_autonomy(system.ledger) or system.autonomy.current().name)

    @app.get("/incidents/{task_id}/answers/{request_id}")
    def answer_of(
        task_id: str, request_id: str, approver: Annotated[str, Depends(approver_of)]
    ) -> ApprovalView:
        """The recorded outcome of the caller's answer to the request; 404 when none.

        A read: it never submits anything, so it cannot answer or re-run a request.
        """
        view = answered_view(
            worker().system,
            task_id,
            request_id=request_id,
            reply_id=message_id(SOURCE, f"{ANSWERED}:{approver}:{request_id}"),
        )
        if view is None:
            raise HTTPException(status_code=404, detail="no recorded answer")
        return view

    @app.post("/incidents/{task_id}/approve")
    def approve(
        task_id: str,
        approver: Annotated[str, Depends(approver_of)],
        answer: Annotated[ApprovalInput, Body()],
    ) -> dict[str, Any]:
        """Answer the pending request request_id names on the task, as the caller.

        The request must be addressed to the caller. The reply id derives from the approver
        and the request, so a retried answer is accepted once; once the request is
        answered, a retry returns the recorded outcome marked duplicate. The response is the
        SubmitResult with the request_id it answered and the decision the Ledger records,
        the first answer's on a retry. 422 without a request_id; 404 when
        the request is neither pending for the caller nor answered by the caller here.
        """
        reply = approval_reply(
            worker().system,
            task_id,
            approver=approver,
            request_id=answer.request_id,
            decision=answer.decision,
            reply_id=message_id(SOURCE, f"{ANSWERED}:{approver}:{answer.request_id}"),
        )
        if reply is None:
            raise HTTPException(status_code=404, detail="no such request for this approver")
        return runnable.submit(reply) | {
            "request_id": answer.request_id,
            "decision": decision_of(reply),
        }

    return app


def app_from_environ() -> FastAPI:
    """The deployed API: the Worker build_worker wires from the environment, API_APPROVERS.

    API_APPROVERS is a JSON object mapping each approver's IAM ARN to the human actor it
    speaks for; a missing or malformed one raises ValueError naming it, without its value.
    Run it with `uvicorn --factory incident_responder.aws.api:app_from_environ`.
    """
    raw = environ.get(APPROVERS_ENV)
    try:
        approvers = loads(raw) if raw is not None else None
    except ValueError:
        approvers = None
    valid = isinstance(approvers, dict) and all(
        isinstance(arn, str) and arn and isinstance(actor, str) and actor.strip()
        for arn, actor in approvers.items()
    )
    if not valid:
        raise ValueError(f"{APPROVERS_ENV} must be a JSON object of IAM ARN to approver actor")
    return create_app(
        lambda: build_worker(environ),
        approvers=approvers,
        trace_project=environ.get(PROJECT_ENV) or None,
        trace_project_url=environ.get(PROJECT_URL_ENV) or None,
    )


def _message(input: IncidentInput | Mapping[str, Any], approver: str) -> Message:
    """The message input stands for, sent by approver under an id scoped to approver."""
    given = IncidentInput.model_validate(input)
    fields = given.model_dump(exclude={"id"}) | {"sender": approver}
    chosen = given.id if given.id is not None else uuid4().hex
    return new_message(**fields, id=scoped_id(approver, chosen))


def _configured_approver(config: RunnableConfig | None) -> str:
    """The approver the server put in config; PermissionError when it put none."""
    configurable = (config or {}).get("configurable") or {}
    approver = configurable.get(APPROVER_KEY)
    if not isinstance(approver, str) or not approver:
        raise PermissionError("submissions need an approver")
    return approver


def _last_seq(ledger: LedgerStore, task_id: str) -> int:
    """The seq of the task's latest Ledger entry, 0 before its first."""
    entries = ledger.read(task_id)
    return entries[-1].seq if entries else 0


def _path(document: Any, *keys: str) -> Any:
    """The value under keys in nested mappings, None when any step is missing."""
    for key in keys:
        if not isinstance(document, Mapping):
            return None
        document = document.get(key)
    return document
