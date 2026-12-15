from json import loads

import pytest
from botocore.credentials import Credentials
from botocore.exceptions import TokenRetrievalError
from conftest import (
    APPROVER_ARN,
    CONFIG,
    KNOWLEDGE_ROOT,
    ApiStack,
    Clock,
    alarm_input,
    identity,
    invoke,
)
from fastapi.testclient import TestClient
from httpx import ConnectError, MockTransport, ReadTimeout, Request, Response
from incident_responder.aws.api import IDENTITY_HEADER, create_app
from incident_responder.budget import BudgetStatus
from incident_responder.config import AppConfig, load_slos
from incident_responder.inspection import (
    AutonomyView,
    HttpInspection,
    IncidentView,
    InspectionClient,
    InspectionError,
    LocalInspection,
    PendingView,
)
from incident_responder.offline import alarm_message, offline_system
from incident_responder.scenarios import SCENARIOS
from incident_responder.timeline import timeline
from incident_responder.tracing import trace_url
from primitives.ledger import EntryKind
from primitives.policy import PROFILES
from primitives.risk import Likelihood
from primitives.tasks import TaskState
from primitives_aws.a2a import sigv4_signer

SCENARIO = SCENARIOS["bad-deploy"]
TASK = "inc-local-1"
BASE = "https://api.example.lambda-url.us-east-1.on.aws/"


@pytest.fixture
def system():
    slos = load_slos(CONFIG / "slos.yaml", "production")
    built, _ = offline_system(
        "bad-deploy",
        AppConfig(),
        slos=slos,
        knowledge_root=KNOWLEDGE_ROOT,
        clock=Clock(SCENARIO.alarm_at),
    )
    return built


@pytest.fixture
def local(system):
    return LocalInspection(system)


@pytest.fixture
def alarmed(system, local):
    system.runtime.submit(alarm_message(SCENARIO, TASK))
    return local


def test_local_inspection_is_an_inspection_client(local):
    assert isinstance(local, InspectionClient)


def test_local_lists_incidents_with_their_state(alarmed):
    assert alarmed.incidents() == [
        IncidentView(task_id=TASK, slo=SCENARIO.alarm_slo, state="input-required")
    ]


def test_local_timeline_projects_the_ledger(alarmed, system):
    view = alarmed.timeline(TASK)
    assert view.task_id == TASK
    assert view.state == TaskState.INPUT_REQUIRED
    assert view.rows == timeline(system.ledger, TASK)
    assert view.links == {}


def test_local_timeline_links_traces_of_a_project(system):
    traced = LocalInspection(system, trace_project="incidents")
    system.runtime.submit(alarm_message(SCENARIO, TASK))
    system.ledger.append(TASK, EntryKind.TASK_STATE, {"state": "working"}, trace_id="t-1")
    assert traced.timeline(TASK).links == {"t-1": trace_url("incidents", "t-1")}


def test_unknown_tasks_and_slos_read_as_none(local):
    assert local.timeline("nope") is None
    assert local.slo("nope") is None
    assert local.pending("nope") == []


def test_local_slo_reports_the_budget_status(local):
    status = local.slo(SCENARIO.alarm_slo)
    assert isinstance(status, BudgetStatus)
    assert status.fast_burn is True


def test_local_autonomy_names_the_profile_and_its_outcomes(local, system):
    view = local.autonomy()
    assert view == AutonomyView(
        profile="balanced",
        outcomes={
            level.value: outcome.value for level, outcome in PROFILES["balanced"].outcomes.items()
        },
    )
    system.autonomy.set("cautious")
    assert local.autonomy().profile == "cautious"


def test_local_pending_names_the_request_and_its_risk(alarmed):
    [request] = alarmed.pending(TASK)
    assert isinstance(request, PendingView)
    assert request.request_id.startswith("approval:")
    assert request.task_id == TASK
    assert request.recipient == "on-call"
    assert request.capability == "rollback"
    assert request.args["service"] == "orders"
    assert request.outcome == "require-approval"
    assert request.level == "high"
    assert request.score == Likelihood(request.likelihood).index * request.severity


def test_local_approve_resumes_the_incident_once(alarmed):
    [request] = alarmed.pending(TASK)
    first = alarmed.approve(TASK, request.request_id)
    assert first.request_id == request.request_id
    assert first.state == TaskState.COMPLETED
    assert first.duplicate is False
    assert alarmed.pending(TASK) == []
    again = alarmed.approve(TASK, request.request_id)
    assert again.duplicate is True
    assert again.state == first.state


def test_local_reject_denies_the_request(alarmed, system):
    [request] = alarmed.pending(TASK)
    alarmed.approve(TASK, request.request_id, "reject")
    acts = [row.what for row in timeline(system.ledger, TASK) if row.who == "on-call"]
    assert acts and all(what.endswith("reject") for what in acts)


def test_a_retried_answer_reports_the_recorded_decision_not_the_retried_one(alarmed):
    [request] = alarmed.pending(TASK)
    first = alarmed.approve(TASK, request.request_id, "reject")
    assert first.decision == "reject" and first.duplicate is False
    again = alarmed.approve(TASK, request.request_id, "approve")
    assert again.decision == "reject" and again.duplicate is True
    assert alarmed.answered(TASK, request.request_id).decision == "reject"


def test_local_approve_of_an_unknown_request_is_none(alarmed):
    assert alarmed.approve(TASK, "approval:other") is None


class Recorder:
    def __init__(self, responses):
        self.requests: list[Request] = []
        self.responses = responses

    def __call__(self, request: Request) -> Response:
        self.requests.append(request)
        return self.responses(request)


def signed(method, url, headers, body):
    return {**headers, "authorization": f"signed {method} {url}", "x-body": body.decode()}


def http_over(handler):
    return HttpInspection(BASE, signer=signed, transport=MockTransport(handler))


def test_http_inspection_is_an_inspection_client():
    assert isinstance(http_over(Recorder(lambda r: Response(200, json=[]))), InspectionClient)


def test_http_signs_every_request_with_the_exact_url():
    recorder = Recorder(lambda request: Response(200, json=[]))
    http_over(recorder).incidents(limit=5)
    [sent] = recorder.requests
    assert sent.method == "GET"
    assert str(sent.url) == f"{BASE}incidents?limit=5"
    assert sent.headers["authorization"] == f"signed GET {BASE}incidents?limit=5"


def test_http_parses_incidents():
    body = [{"task_id": "inc-1", "slo": "checkout-availability", "state": "working"}]
    client = http_over(Recorder(lambda request: Response(200, json=body)))
    assert client.incidents() == [IncidentView(**body[0])]


def test_http_parses_a_timeline_with_its_trace_links():
    body = {
        "task_id": "inc-1",
        "state": "working",
        "rows": [
            {"seq": 1, "kind": "state", "who": "runtime", "what": "state working", "trace": "t1"}
        ],
        "links": {"t1": "https://smith.langchain.com/x"},
    }
    recorder = Recorder(lambda request: Response(200, json=body))
    view = http_over(recorder).timeline("inc 1")
    assert recorder.requests[0].url.raw_path == b"/incidents/inc%201/timeline"
    assert view.rows[0].trace == "t1"
    assert view.links == body["links"]


def test_http_reads_a_missing_resource_as_none():
    client = http_over(Recorder(lambda request: Response(404, json={"detail": "unknown"})))
    assert client.timeline("nope") is None
    assert client.slo("nope") is None
    assert client.approve("inc-1", "approval:x") is None


def test_http_approve_waits_longer_than_a_read_for_the_resumed_run():
    answer = {"task_id": "inc-1", "state": "completed", "request_id": "approval:a"}
    recorder = Recorder(
        lambda request: Response(200, json=answer if request.method == "POST" else [])
    )
    client = http_over(recorder)
    client.pending("inc-1")
    client.approve("inc-1", "approval:a")
    read, approve = recorder.requests
    assert read.extensions["timeout"]["read"] == 30.0
    assert approve.extensions["timeout"]["read"] == 120.0


def test_http_approve_that_times_out_says_it_was_submitted():
    def slow(request):
        raise ReadTimeout("slow", request=request)

    with pytest.raises(InspectionError, match="submitted.*refresh"):
        http_over(slow).approve("inc-1", "approval:a")


def test_http_pending_of_an_unknown_task_is_empty():
    client = http_over(Recorder(lambda request: Response(200, json=[])))
    assert client.pending("nope") == []


def test_http_approve_posts_the_request_id_and_decision_signed():
    answer = {
        "task_id": "inc-1",
        "state": "completed",
        "outbox": [],
        "duplicate": False,
        "request_id": "approval:a",
    }
    recorder = Recorder(lambda request: Response(200, json=answer))
    outcome = http_over(recorder).approve("inc-1", "approval:a", "reject")
    [sent] = recorder.requests
    assert sent.method == "POST"
    assert sent.url.path == "/incidents/inc-1/approve"
    assert loads(sent.content) == {"request_id": "approval:a", "decision": "reject"}
    assert sent.headers["x-body"] == sent.content.decode()
    assert sent.headers["content-type"] == "application/json"
    assert outcome.request_id == "approval:a"
    assert outcome.state == "completed"


@pytest.mark.parametrize("status", [400, 403, 500])
def test_http_failures_raise_an_inspection_error(status):
    client = http_over(Recorder(lambda request: Response(status, json={"detail": "no"})))
    with pytest.raises(InspectionError) as raised:
        client.incidents()
    assert str(status) in str(raised.value)


def test_http_transport_errors_raise_an_inspection_error():
    def refuse(request):
        raise ConnectError("refused", request=request)

    with pytest.raises(InspectionError):
        http_over(refuse).autonomy()


def test_http_signs_with_sigv4_for_lambda():
    recorder = Recorder(lambda request: Response(200, json=[]))
    signer = sigv4_signer(Credentials("AKIDEXAMPLE", "secret-example"), "us-east-1")
    HttpInspection(BASE, signer=signer, transport=MockTransport(recorder)).incidents()
    authorization = recorder.requests[0].headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-east-1/lambda/aws4_request" in authorization
    assert "secret-example" not in authorization


def test_http_and_local_see_the_same_views():
    stack = ApiStack()
    api = TestClient(create_app(stack.build, approvers={APPROVER_ARN: "on-call"}))
    invoke(api, alarm_input(), identity())
    context = identity()[IDENTITY_HEADER]

    def through_api(request):
        headers = {**request.headers, IDENTITY_HEADER: context}
        answered = api.request(
            request.method, str(request.url), headers=headers, content=request.content
        )
        return Response(answered.status_code, content=answered.content)

    def signer(method, url, headers, body):
        return dict(headers)

    transport = MockTransport(through_api)
    remote = HttpInspection("http://testserver/", signer=signer, transport=transport)
    local = LocalInspection(stack.worker.system)
    task = "inc-http-1"
    assert remote.incidents() == local.incidents()
    assert remote.timeline(task) == local.timeline(task)
    assert remote.slo(SCENARIO.alarm_slo) == local.slo(SCENARIO.alarm_slo)
    assert remote.autonomy() == local.autonomy()
    [request] = remote.pending(task)
    assert [request] == local.pending(task)
    outcome = remote.approve(task, request.request_id)
    assert outcome.state == TaskState.COMPLETED
    assert remote.pending(task) == []


def test_http_failures_carry_the_status_the_api_answered():
    client = http_over(Recorder(lambda request: Response(403, json={"detail": "no"})))
    with pytest.raises(InspectionError) as raised:
        client.autonomy()
    assert raised.value.status == 403


def test_http_signing_failures_raise_an_inspection_error():
    def expired(method, url, headers, body):
        raise TokenRetrievalError(provider="sso", error_msg="token expired for secret-session")

    recorder = Recorder(lambda request: Response(200, json=[]))
    client = HttpInspection(BASE, signer=expired, transport=MockTransport(recorder))
    with pytest.raises(InspectionError) as raised:
        client.incidents()
    assert "TokenRetrievalError" in str(raised.value)
    assert "secret-session" not in str(raised.value)
    assert raised.value.status is None
    assert recorder.requests == []


def test_http_bodies_that_are_not_json_raise_an_inspection_error():
    client = http_over(Recorder(lambda request: Response(200, content=b"<html>")))
    with pytest.raises(InspectionError):
        client.incidents()


@pytest.mark.parametrize(
    ("call", "body"),
    [
        (lambda client: client.incidents(), [{"task_id": 1}]),
        (lambda client: client.timeline("inc-1"), {"rows": "none"}),
        (lambda client: client.slo("checkout-availability"), {"slo": "x"}),
        (lambda client: client.pending("inc-1"), {"not": "a list"}),
        (lambda client: client.approve("inc-1", "approval:a"), {"state": 3}),
        (lambda client: client.autonomy(), {"profile": None}),
    ],
)
def test_http_answers_of_the_wrong_shape_raise_an_inspection_error(call, body):
    client = http_over(Recorder(lambda request: Response(200, json=body)))
    with pytest.raises(InspectionError):
        call(client)


def test_local_answered_reads_the_recorded_outcome_without_answering(alarmed):
    request = alarmed.pending(TASK)[0]
    assert alarmed.answered(TASK, request.request_id) is None
    assert alarmed.pending(TASK)
    done = alarmed.approve(TASK, request.request_id)
    seen = alarmed.answered(TASK, request.request_id)
    assert seen.request_id == request.request_id
    assert seen.state == done.state
    assert seen.duplicate is True
    assert alarmed.answered(TASK, "approval:other") is None
