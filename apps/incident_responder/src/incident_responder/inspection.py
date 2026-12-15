"""Reading and answering incidents through one interface, in process or over the HTTP API.

An InspectionClient sees the responder as the HTTP API shows it: recent incidents, an
incident's timeline with its trace links, an SLO's error budget, the requests an incident
waits on, the autonomy profile in force, and the answer to one named approval request. This
module owns those views, so the API serves exactly what LocalInspection computes in
process and what HttpInspection parses back; a viewer written against the protocol works
the same on the offline demo and on the deployed responder.

Missing things read as nothing rather than as errors: an unknown task has no timeline and
no pending requests, an unknown SLO no status, and an answer to a request that is neither
pending for the approver nor answered by them is None. HttpInspection raises
InspectionError, and nothing else, when a request could not be signed or sent, the API
refused it, or its answer was not the view it promised.
"""

from collections.abc import Mapping
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import quote, urlencode

from httpx import BaseTransport, Client, HTTPError, Response, Timeout, TimeoutException
from primitives.ledger import EntryKind, LedgerStore
from primitives.messages import Act, Message, data_of, message_id, new_message
from primitives.policy import PROFILES
from primitives_aws.a2a import Signer
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from incident_responder.budget import BudgetStatus
from incident_responder.capabilities import UNKNOWN_SLO
from incident_responder.incidents import incidents
from incident_responder.system import System
from incident_responder.timeline import Row, timeline
from incident_responder.tracing import trace_url

MAX_LIST = 100
BUDGET_CAPABILITY = "budget_status"
LOCAL_SOURCE = "local"
ANSWERED = "approve"
DEFAULT_TIMEOUT = 30.0
APPROVE_TIMEOUT = 120.0
CONNECT_TIMEOUT = 5.0
JSON = "application/json"

Decision = Literal["approve", "reject"]


class IncidentView(BaseModel):
    """An incident in its latest lifecycle state, with the SLO it was opened for."""

    task_id: str
    slo: str | None
    state: str


class TimelineView(BaseModel):
    """An incident's lifecycle state and its timeline rows, in Ledger order.

    links maps each trace id the rows carry to its LangSmith URL; it is empty unless a
    LangSmith project was given.
    """

    task_id: str
    state: str | None
    rows: list[Row]
    links: dict[str, str] = Field(default_factory=dict)


class PendingView(BaseModel):
    """An approval request an incident waits on: who asks whom, for what, at what risk.

    The risk is the gateway's assessment when it asked: likelihood (A to E) times effective
    severity gives the score, bucketed into level; outcome is what the autonomy profile
    made of that level. The risk fields are None for a request the gateway did not assess.
    """

    request_id: str
    task_id: str
    sender: str
    recipient: str
    capability: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    outcome: str | None = None
    likelihood: str | None = None
    severity: int | None = None
    score: int | None = None
    level: str | None = None


class AutonomyView(BaseModel):
    """The autonomy profile in force and the outcome it gives each risk level."""

    profile: str
    outcomes: dict[str, str]


class ApprovalView(BaseModel):
    """What answering a request did: the task's state after it, and whether it was a retry.

    decision is the answer the Ledger records, which on a retry is the first answer given,
    not the one the retry asked for; None only when an older api did not report it.
    """

    request_id: str
    task_id: str
    state: str
    duplicate: bool = False
    decision: Decision | None = None


class InspectionError(RuntimeError):
    """The responder could not be asked, or refused to answer, as opposed to a missing thing.

    status is the HTTP status the API answered with, None when no answer came back.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        """Describe the failure in message, with the API's HTTP status when it answered."""
        super().__init__(message)
        self.status = status


@runtime_checkable
class InspectionClient(Protocol):
    """The read view of the responder plus the one write a human makes: answering a request."""

    def incidents(self, limit: int = MAX_LIST) -> list[IncidentView]:
        """The most recently written incidents, newest first, at most limit (1 to 100)."""
        ...

    def timeline(self, task_id: str) -> TimelineView | None:
        """The incident's timeline, None when nothing is recorded for task_id."""
        ...

    def slo(self, name: str) -> BudgetStatus | None:
        """The SLO's error budget and burn rates now, None when no SLO has that name."""
        ...

    def pending(self, task_id: str) -> list[PendingView]:
        """The requests the incident waits on now, empty when it waits on none."""
        ...

    def approve(
        self, task_id: str, request_id: str, decision: Decision = "approve"
    ) -> ApprovalView | None:
        """Answer the named request as the approver; None when it is not theirs to answer."""
        ...

    def answered(self, task_id: str, request_id: str) -> ApprovalView | None:
        """The recorded outcome of the approver's earlier answer to the request, read-only.

        None when the approver has not answered it; never answers anything itself.
        """
        ...

    def autonomy(self) -> AutonomyView:
        """The autonomy profile in force."""
        ...


def incident_views(ledger: LedgerStore, limit: int) -> list[IncidentView]:
    """The incidents among the limit most recently written tasks, newest first."""
    return [
        IncidentView(task_id=found.task_id, slo=found.slo, state=found.state.value)
        for found in incidents(ledger, limit)
    ]


def timeline_view(
    system: System, task_id: str, project: str | None, project_url: str | None = None
) -> TimelineView | None:
    """The task's timeline view, None for an unknown task.

    Trace ids are linked when a LangSmith project_url or project name is given, through
    trace_url; with neither, links is empty.
    """
    if not system.ledger.read(task_id):
        return None
    rows = timeline(system.ledger, task_id)
    try:
        state: str | None = system.runtime.state(task_id).value
    except KeyError:
        state = None
    links = (
        {
            row.trace: trace_url(project, row.trace, project_url=project_url)
            for row in rows
            if row.trace is not None
        }
        if project or project_url
        else {}
    )
    return TimelineView(task_id=task_id, state=state, rows=rows, links=links)


def slo_status(system: System, name: str) -> dict[str, Any] | None:
    """The SLO's budget status as the budget_status capability reports it, None if unknown."""
    capability = system.registry.get(BUDGET_CAPABILITY)
    status = capability.handler(capability.input_model.model_validate({"slo": name}))
    return None if status == UNKNOWN_SLO else status


def pending_views(system: System, task_id: str) -> list[PendingView]:
    """The requests task_id waits on now, each with the risk the gateway assessed."""
    return [pending_view(request) for request in system.runtime.pending_requests(task_id=task_id)]


def pending_view(request: Message) -> PendingView:
    """The view of one approval request, read from the gateway's summary in its data."""
    data = data_of(request)
    decision = _mapping(data.get("decision"))
    assessment = _mapping(decision.get("assessment"))
    return PendingView(
        request_id=request.id,
        task_id=request.task_id,
        sender=request.sender,
        recipient=request.recipient,
        capability=data.get("capability"),
        args=_mapping(data.get("args")),
        outcome=decision.get("outcome"),
        likelihood=assessment.get("likelihood"),
        severity=assessment.get("severity"),
        score=assessment.get("score"),
        level=assessment.get("level"),
    )


def answered_view(
    system: System, task_id: str, *, request_id: str, reply_id: str
) -> ApprovalView | None:
    """The outcome recorded for the answer under reply_id, None when none is recorded.

    Reads the Ledger and the task's state only; it never submits anything.
    """
    recorded = _recorded(system.ledger, task_id, reply_id)
    if recorded is None:
        return None
    return ApprovalView(
        request_id=request_id,
        task_id=task_id,
        state=system.runtime.state(task_id).value,
        duplicate=True,
        decision=decision_of(recorded),
    )


def decision_of(reply: Message) -> Decision:
    """The decision an approver's reply records: approve for an approve act, else reject."""
    return "approve" if reply.act is Act.APPROVE else "reject"


def autonomy_view(profile: str) -> AutonomyView:
    """The view of the named autonomy profile with the outcome of each risk level."""
    outcomes = PROFILES[profile].outcomes.items()
    return AutonomyView(
        profile=profile, outcomes={level.value: outcome.value for level, outcome in outcomes}
    )


def approval_reply(
    system: System,
    task_id: str,
    *,
    approver: str,
    request_id: str,
    decision: Decision,
    reply_id: str,
) -> Message | None:
    """The reply that answers request_id on the task as approver, None when there is none.

    A request pending on the task and addressed to approver is answered by a new reply
    under reply_id; once answered, the reply recorded under reply_id is returned again, so
    submitting it is a duplicate that reports the recorded outcome. Naming the request
    keeps a retry from ever answering a later request pending on the same task.
    """
    waiting = next(
        (
            request
            for request in system.runtime.pending_requests(task_id=task_id)
            if request.id == request_id and request.recipient == approver
        ),
        None,
    )
    if waiting is None:
        return _recorded(system.ledger, task_id, reply_id)
    return new_message(
        id=reply_id,
        task_id=task_id,
        sender=approver,
        recipient=waiting.sender,
        act=Act(decision),
        in_reply_to=waiting.id,
    )


class LocalInspection:
    """An InspectionClient over a System in this process, answering as its approver.

    Every view is computed by the same functions the HTTP API serves them with. Answers are
    recorded under local:approve:<approver>:<request id>, so a repeated click is one answer.
    """

    def __init__(
        self,
        system: System,
        *,
        trace_project: str | None = None,
        trace_project_url: str | None = None,
    ) -> None:
        """Inspect system, linking trace ids into trace_project_url or trace_project if given."""
        self._system = system
        self._project = trace_project
        self._project_url = trace_project_url

    def incidents(self, limit: int = MAX_LIST) -> list[IncidentView]:
        """The most recently written incidents, newest first, at most limit."""
        return incident_views(self._system.ledger, max(1, min(limit, MAX_LIST)))

    def timeline(self, task_id: str) -> TimelineView | None:
        """The incident's timeline, None when nothing is recorded for task_id."""
        return timeline_view(self._system, task_id, self._project, self._project_url)

    def slo(self, name: str) -> BudgetStatus | None:
        """The SLO's error budget and burn rates at the system's clock."""
        status = slo_status(self._system, name)
        return None if status is None else BudgetStatus.model_validate(status)

    def pending(self, task_id: str) -> list[PendingView]:
        """The requests the incident waits on now."""
        return pending_views(self._system, task_id)

    def approve(
        self, task_id: str, request_id: str, decision: Decision = "approve"
    ) -> ApprovalView | None:
        """Answer the named request as the system's approver and run the task on."""
        approver = self._system.approver
        reply = approval_reply(
            self._system,
            task_id,
            approver=approver,
            request_id=request_id,
            decision=decision,
            reply_id=message_id(LOCAL_SOURCE, f"{ANSWERED}:{approver}:{request_id}"),
        )
        if reply is None:
            return None
        result = self._system.runtime.submit(reply)
        return ApprovalView.model_validate(
            result.model_dump(mode="json")
            | {"request_id": request_id, "decision": decision_of(reply)}
        )

    def answered(self, task_id: str, request_id: str) -> ApprovalView | None:
        """The outcome recorded for the system's approver's answer to the request."""
        approver = self._system.approver
        return answered_view(
            self._system,
            task_id,
            request_id=request_id,
            reply_id=message_id(LOCAL_SOURCE, f"{ANSWERED}:{approver}:{request_id}"),
        )

    def autonomy(self) -> AutonomyView:
        """The autonomy profile the gateway applies now."""
        return autonomy_view(self._system.autonomy.current().name)


_INCIDENTS = TypeAdapter(list[IncidentView])
_PENDING = TypeAdapter(list[PendingView])
_TIMELINE = TypeAdapter(TimelineView)
_STATUS = TypeAdapter(BudgetStatus)
_APPROVAL = TypeAdapter(ApprovalView)
_AUTONOMY = TypeAdapter(AutonomyView)


class HttpInspection:
    """An InspectionClient over the deployed HTTP API, every request signed by signer.

    base_url is the API's root, such as the Function URL. The signer sees the method, the
    exact URL with its query, the headers and the body, which are then sent unchanged, as
    SigV4 requires; sigv4_signer(credentials, region) signs for a Lambda Function URL. The
    client keeps no credentials of its own. Each request waits at most CONNECT_TIMEOUT to
    connect and timeout seconds for each read, except approve, which waits at least
    APPROVE_TIMEOUT because the api runs the resumed incident (remediation and its
    verification) before it answers; transport replaces the network, as in tests.
    """

    def __init__(
        self,
        base_url: str,
        *,
        signer: Signer,
        transport: BaseTransport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """Reach the API at base_url with requests signer signs."""
        self._base = base_url.rstrip("/")
        self._approve_timeout = Timeout(max(timeout, APPROVE_TIMEOUT), connect=CONNECT_TIMEOUT)
        self._signer = signer
        self._client = Client(
            transport=transport, timeout=Timeout(timeout, connect=CONNECT_TIMEOUT)
        )

    def incidents(self, limit: int = MAX_LIST) -> list[IncidentView]:
        """The most recently written incidents, newest first, at most limit."""
        response = self._send("GET", "/incidents", {"limit": max(1, min(limit, MAX_LIST))})
        return _parsed(_INCIDENTS, _found(response, []))

    def timeline(self, task_id: str) -> TimelineView | None:
        """The incident's timeline, None when the API knows no such task."""
        found = _found(self._send("GET", f"/incidents/{_segment(task_id)}/timeline"), None)
        return None if found is None else _parsed(_TIMELINE, found)

    def slo(self, name: str) -> BudgetStatus | None:
        """The SLO's error budget and burn rates now, None when the API knows no such SLO."""
        found = _found(self._send("GET", f"/slo/{_segment(name)}"), None)
        return None if found is None else _parsed(_STATUS, found)

    def pending(self, task_id: str) -> list[PendingView]:
        """The requests the incident waits on now."""
        response = self._send("GET", f"/incidents/{_segment(task_id)}/pending")
        return _parsed(_PENDING, _found(response, []))

    def approve(
        self, task_id: str, request_id: str, decision: Decision = "approve"
    ) -> ApprovalView | None:
        """Answer the named request as the approver the caller's identity maps to.

        A read that times out raises InspectionError saying the answer was submitted, since
        the api may still be running the incident on; the timeline shows how it went.
        """
        body = {"request_id": request_id, "decision": decision}
        path = f"/incidents/{_segment(task_id)}/approve"
        try:
            response = self._send("POST", path, body=body, timeout=self._approve_timeout)
        except InspectionError as error:
            if isinstance(error.__cause__, TimeoutException):
                raise InspectionError(
                    f"POST {path} timed out: the answer was submitted and the incident may "
                    "still be running; refresh the timeline"
                ) from error
            raise
        found = _found(response, None)
        return None if found is None else _parsed(_APPROVAL, found)

    def answered(self, task_id: str, request_id: str) -> ApprovalView | None:
        """The outcome recorded for the caller's answer to the request, None when none."""
        path = f"/incidents/{_segment(task_id)}/answers/{_segment(request_id)}"
        found = _found(self._send("GET", path), None)
        return None if found is None else _parsed(_APPROVAL, found)

    def autonomy(self) -> AutonomyView:
        """The autonomy profile the deployment records as in force."""
        found = _found(self._send("GET", "/autonomy"), None)
        if found is None:
            raise InspectionError("GET /autonomy answered 404", 404)
        return _parsed(_AUTONOMY, found)

    def _send(
        self,
        method: str,
        path: str,
        query: Mapping[str, Any] | None = None,
        *,
        body: Mapping[str, Any] | None = None,
        timeout: Timeout | None = None,
    ) -> Response:
        """Send one signed request; InspectionError when it cannot be signed or sent.

        timeout replaces the client's own for this request.

        Signing reads the credentials, which can fail on their own, such as an expired SSO
        session that cannot be refreshed; such a failure is reported by its type alone, so
        no credential detail reaches the message.
        """
        url = f"{self._base}{path}" + (f"?{urlencode(query)}" if query else "")
        content = b"" if body is None else TypeAdapter(dict[str, Any]).dump_json(dict(body))
        headers = {"content-type": JSON} if body is not None else {}
        try:
            signed = self._signer(method, url, headers, content)
        except Exception as error:
            raise InspectionError(
                f"{method} {path} could not be signed: {type(error).__name__}"
            ) from error
        try:
            if timeout is None:
                return self._client.request(method, url, headers=signed, content=content)
            return self._client.request(
                method, url, headers=signed, content=content, timeout=timeout
            )
        except HTTPError as error:
            raise InspectionError(f"{method} {path} failed: {type(error).__name__}") from error


def _found(response: Response, missing: Any) -> Any:
    """The JSON body of a success, missing for a 404, InspectionError for anything else."""
    if response.status_code == 404:
        return missing
    request = f"{response.request.method} {response.request.url.path}"
    if not response.is_success:
        raise InspectionError(f"{request} answered {response.status_code}", response.status_code)
    try:
        return response.json()
    except ValueError as error:
        raise InspectionError(f"{request} answered with a body that is not JSON") from error


def _parsed[T](adapter: TypeAdapter[T], found: Any) -> T:
    """found validated as the view adapter describes; InspectionError when it is not one."""
    try:
        return adapter.validate_python(found)
    except ValidationError as error:
        raise InspectionError(
            f"the API answered with an unexpected shape ({error.error_count()} errors)"
        ) from error


def _segment(value: str) -> str:
    """value escaped as one URL path segment."""
    return quote(value, safe="")


def _mapping(value: Any) -> dict[str, Any]:
    """value as a dict when it is a mapping, else empty."""
    return dict(value) if isinstance(value, Mapping) else {}


def _recorded(ledger: LedgerStore, task_id: str, reply_id: str) -> Message | None:
    """The message recorded on the task under reply_id, None when there is none."""
    for entry in ledger.read(task_id):
        if entry.kind is EntryKind.MESSAGE and entry.payload.get("id") == reply_id:
            return Message.model_validate(entry.payload)
    return None
