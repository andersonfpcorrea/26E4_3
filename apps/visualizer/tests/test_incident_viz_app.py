from pathlib import Path

import pytest
from botocore.credentials import Credentials
from httpx import MockTransport, Request, Response
from incident_responder.budget import BudgetStatus
from incident_responder.inspection import (
    ApprovalView,
    AutonomyView,
    HttpInspection,
    IncidentView,
    PendingView,
    TimelineView,
)
from incident_responder.timeline import Row
from primitives_aws.a2a import sigv4_signer
from streamlit.testing.v1 import AppTest
from visualizer.offline import OfflineSession
from visualizer.remote import remote_client, signing_region

APP = Path(__file__).resolve().parents[1] / "src" / "visualizer" / "app.py"
SLO = "checkout-availability"
TASK = "inc-1"
REQUEST = "approval:commander-rollback-1"
BASE = "https://api.example.lambda-url.us-east-1.on.aws/"
SECRET = "secret-example-key"
TIMEOUT = 60
PANELS = {"Service level", "Autonomy", "Incidents", "Timeline", "Approvals"}

STATUS = BudgetStatus(
    slo=SLO,
    target=0.999,
    budget_remaining=0.978,
    burn_rate_1h=16.0,
    burn_rate_5m=16.2,
    burn_rate_6h=4.0,
    burn_rate_30m=16.1,
    fast_burn=True,
    slow_burn=False,
    hours_to_exhaustion=3.5,
)
TIMELINE = TimelineView(
    task_id=TASK,
    state="input-required",
    rows=[
        Row(seq=1, kind="message", who="cloudwatch", what="cloudwatch -> incident request"),
        Row(seq=2, kind="state", who="runtime", what="state working", trace="t-1"),
    ],
    links={"t-1": "https://smith.langchain.com/projects/p/incidents/r/t-1"},
)
PENDING = PendingView(
    request_id=REQUEST,
    task_id=TASK,
    sender="remediator",
    recipient="on-call",
    capability="rollback",
    args={"service": "orders"},
    outcome="require-approval",
    likelihood="B",
    severity=3,
    score=12,
    level="high",
)
AUTONOMY = AutonomyView(
    profile="balanced",
    outcomes={"low": "allow", "medium": "notify", "high": "require-approval", "extreme": "deny"},
)


class FakeClient:
    def __init__(self):
        self.answers = []

    def incidents(self, limit=100):
        return [IncidentView(task_id=TASK, slo=SLO, state="input-required")]

    def timeline(self, task_id):
        return TIMELINE

    def slo(self, name):
        return STATUS

    def pending(self, task_id):
        return [] if self.answers else [PENDING]

    def approve(self, task_id, request_id, decision="approve"):
        self.answers.append((task_id, request_id, decision))
        return ApprovalView(request_id=request_id, task_id=task_id, state="completed")

    def autonomy(self):
        return AUTONOMY


def dashboard(client):
    from visualizer.dashboard import render

    render(client, slo="checkout-availability", refresh=None)


def run_dashboard(client):
    at = AppTest.from_function(dashboard, kwargs={"client": client}, default_timeout=TIMEOUT)
    return at.run()


def texts(at):
    return " ".join(
        str(element.value)
        for kind in ("markdown", "caption", "subheader", "header", "title", "success", "error")
        for element in getattr(at, kind)
    )


def subheaders(at):
    return {element.value.split(":")[0] for element in at.subheader}


def test_the_dashboard_shows_every_panel():
    at = run_dashboard(FakeClient())
    assert not at.exception
    assert PANELS <= subheaders(at)
    labels = {metric.label for metric in at.metric}
    assert {"Error budget remaining", "Burn rate 1h", "Burn rate 5m"} <= labels
    shown = texts(at)
    assert "Fast burn" in shown
    assert "balanced" in shown
    assert REQUEST in shown
    assert "B x 3 = 12 (high)" in shown


def test_approve_calls_the_client_with_the_request_id():
    client = FakeClient()
    at = run_dashboard(client)
    at.button(key=f"approve:{REQUEST}").click().run()
    assert client.answers == [(TASK, REQUEST, "approve")]
    assert not at.exception
    assert "approved" in texts(at)


def test_reject_calls_the_client_with_the_request_id():
    client = FakeClient()
    at = run_dashboard(client)
    at.button(key=f"reject:{REQUEST}").click().run()
    assert client.answers == [(TASK, REQUEST, "reject")]


def test_an_unreachable_api_is_shown_not_raised():
    def refuse(request: Request) -> Response:
        return Response(403, json={"detail": "no caller identity"})

    client = HttpInspection(
        BASE, signer=lambda m, u, h, b: dict(h), transport=MockTransport(refuse)
    )
    at = run_dashboard(client)
    assert not at.exception
    assert "403" in " ".join(str(element.value) for element in at.error)


def remote_answers(request: Request) -> Response:
    path = request.url.path
    if path == "/incidents":
        return Response(200, json=[{"task_id": TASK, "slo": SLO, "state": "input-required"}])
    if path.endswith("/timeline"):
        return Response(200, json=TIMELINE.model_dump(mode="json"))
    if path.endswith("/pending"):
        return Response(200, json=[PENDING.model_dump(mode="json")])
    if path.startswith("/slo/"):
        return Response(200, json=STATUS.model_dump(mode="json"))
    if path == "/autonomy":
        return Response(200, json=AUTONOMY.model_dump(mode="json"))
    return Response(404)


def test_credentials_never_reach_the_session_state():
    sent = []

    def answer(request):
        sent.append(request)
        return remote_answers(request)

    signer = sigv4_signer(Credentials("AKIDEXAMPLE", SECRET), "us-east-1")
    at = run_dashboard(HttpInspection(BASE, signer=signer, transport=MockTransport(answer)))
    assert not at.exception
    assert sent and all("authorization" in request.headers for request in sent)
    state = at.session_state.to_dict()
    assert state
    for value in map(repr, state.values()):
        assert SECRET not in value
        assert "AKIDEXAMPLE" not in value
        assert "Credentials" not in value
        assert "HttpInspection" not in value


def test_remote_client_signs_with_the_default_session(monkeypatch):
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_CONFIG_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    sent = []

    def answer(request):
        sent.append(request)
        return remote_answers(request)

    client = remote_client(BASE, region="us-east-1", transport=MockTransport(answer))
    assert client.incidents()[0].task_id == TASK
    authorization = sent[0].headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-east-1/lambda/aws4_request" in authorization


def test_remote_client_without_credentials_is_refused(monkeypatch):
    for name in ("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", raising=False)
    monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", raising=False)
    with pytest.raises(ValueError, match="credentials"):
        remote_client(BASE, region="us-east-1")


def test_the_offline_session_plays_the_bad_deploy_to_an_approval():
    session = OfflineSession()
    assert session.client.incidents() == []
    before = session.client.slo(session.slo).budget_remaining
    while not session.alarmed:
        session.advance()
    assert session.client.slo(session.slo).budget_remaining < before
    [incident] = session.client.incidents()
    assert incident.state == "input-required"
    [request] = session.client.pending(incident.task_id)
    assert request.capability == "rollback"
    assert session.client.approve(incident.task_id, request.request_id).state == "completed"
    session.advance()
    assert session.client.incidents()[0].state == "completed"


@pytest.fixture
def offline_app(monkeypatch):
    monkeypatch.setenv("VIZ_MODE", "offline")
    monkeypatch.delenv("VIZ_AUTOPLAY", raising=False)
    return AppTest.from_file(str(APP), default_timeout=TIMEOUT)


def test_the_offline_app_renders_every_panel(offline_app):
    at = offline_app.run()
    assert not at.exception
    assert PANELS <= subheaders(at)
    assert "offline" in texts(at)


def test_the_offline_app_steps_to_an_approval_and_resolves_it(offline_app):
    at = offline_app.run()
    for _ in range(20):
        if at.button(key="advance").disabled:
            break
        at.button(key="advance").click().run()
    approve = [button for button in at.button if button.key.startswith("approve:")]
    assert len(approve) == 1
    assert approve[0].key.removeprefix("approve:") in texts(at)
    approve[0].click().run()
    assert not at.exception
    assert "completed" in texts(at)
    assert not [button for button in at.button if button.key.startswith("approve:")]


def test_the_remote_app_without_an_api_url_says_so(monkeypatch):
    monkeypatch.setenv("VIZ_MODE", "remote")
    monkeypatch.delenv("API_URL", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "API_URL" in " ".join(str(element.value) for element in at.error)


def isolated_session(monkeypatch, region):
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_DEFAULT_REGION", region)


def scope_of(url, monkeypatch, region=None):
    sent = []

    def answer(request):
        sent.append(request)
        return remote_answers(request)

    remote_client(url, region=region, transport=MockTransport(answer)).incidents()
    return sent[0].headers["authorization"].split("Credential=")[1].split(",")[0]


def test_remote_client_signs_in_the_function_url_region(monkeypatch):
    isolated_session(monkeypatch, "eu-west-1")
    url = "https://abc123.lambda-url.us-east-2.on.aws/"
    assert scope_of(url, monkeypatch).endswith("/us-east-2/lambda/aws4_request")


def test_an_explicit_region_overrides_the_function_url(monkeypatch):
    isolated_session(monkeypatch, "eu-west-1")
    url = "https://abc123.lambda-url.us-east-2.on.aws/"
    assert scope_of(url, monkeypatch, "sa-east-1").endswith("/sa-east-1/lambda/aws4_request")


def test_other_urls_sign_in_the_session_region(monkeypatch):
    isolated_session(monkeypatch, "eu-west-1")
    assert scope_of("https://api.example.com/", monkeypatch).endswith(
        "/eu-west-1/lambda/aws4_request"
    )


@pytest.mark.parametrize(
    ("url", "region", "session", "expected"),
    [
        ("https://x1.lambda-url.ap-south-1.on.aws/", None, "eu-west-1", "ap-south-1"),
        ("https://x1.lambda-url.ap-south-1.on.aws/", "us-west-2", None, "us-west-2"),
        ("https://api.example.com/", None, None, "us-east-1"),
        ("https://lambda-url.ap-south-1.on.aws.evil.example/", None, "eu-west-1", "eu-west-1"),
    ],
)
def test_signing_region(url, region, session, expected):
    assert signing_region(url, region=region, session_region=session) == expected


def test_a_forbidden_answer_hints_at_credentials_and_region():
    def refuse(request: Request) -> Response:
        return Response(403, json={"message": "Forbidden"})

    client = HttpInspection(
        BASE, signer=lambda m, u, h, b: dict(h), transport=MockTransport(refuse)
    )
    shown = " ".join(str(element.value) for element in run_dashboard(client).error)
    assert "403" in shown
    assert "Check your AWS credentials and region; the API requires IAM." in shown


def test_wrong_shaped_answers_are_shown_not_raised():
    def garbled(request: Request) -> Response:
        return Response(200, content=b"<html>")

    client = HttpInspection(
        BASE, signer=lambda m, u, h, b: dict(h), transport=MockTransport(garbled)
    )
    at = run_dashboard(client)
    assert not at.exception
    assert "not JSON" in " ".join(str(element.value) for element in at.error)


class CountingStepper:
    def __init__(self, steps):
        self.steps = steps
        self.advances = 0

    @property
    def alarmed(self):
        return self.advances >= self.steps

    @property
    def stage(self):
        return f"step {self.advances}"

    def advance(self):
        if not self.alarmed:
            self.advances += 1


def stepped(client, stepper):
    from visualizer.dashboard import render

    render(client, slo="checkout-availability", refresh=5, stepper=stepper, autoplay=True)


def test_next_step_under_autoplay_plays_one_step_and_disables_when_done():
    stepper = CountingStepper(steps=3)
    at = AppTest.from_function(
        stepped, kwargs={"client": FakeClient(), "stepper": stepper}, default_timeout=TIMEOUT
    ).run()
    assert stepper.advances == 1
    assert not at.button(key="advance").disabled
    at.button(key="advance").click().run()
    assert stepper.advances == 2
    assert not at.button(key="advance").disabled
    at.button(key="advance").click().run()
    assert stepper.advances == 3
    assert at.button(key="advance").disabled
    assert "step 3" in " ".join(str(element.value) for element in at.info)
