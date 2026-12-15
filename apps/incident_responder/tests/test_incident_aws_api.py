from json import dumps, loads

import pytest
from conftest import (
    APPROVER_ARN,
    HTTP_TASK,
    ApiStack,
    alarm_input,
    identity,
    invoke,
)
from fastapi.testclient import TestClient
from incident_responder.aws.api import (
    APPROVERS_ENV,
    IDENTITY_HEADER,
    IncidentInput,
    IncidentRunnable,
    app_from_environ,
    create_app,
    scoped_id,
)
from incident_responder.incidents import reserved_task
from incident_responder.scenarios import SCENARIOS
from incident_responder.timeline import timeline
from primitives.ledger import EntryKind
from primitives.tasks import TaskState
from primitives_aws.telegram import COMMAND_TASK

SCENARIO = SCENARIOS["bad-deploy"]
SLO = SCENARIO.alarm_slo
VIEWER_ARN = "arn:aws:sts::123456789012:assumed-role/Viewer/bob"
TASK = HTTP_TASK


@pytest.fixture
def stack():
    return ApiStack()


@pytest.fixture
def client(stack):
    return TestClient(create_app(stack.build, approvers={APPROVER_ARN: "on-call"}))


def plain_input(task_id, message_id):
    return {"id": message_id, "task_id": task_id, "recipient": "incident", "act": "inform"}


def recorded_message(ledger, task_id, message_id, actor="on-call"):
    entry = ledger.find(task_id, f"msg:{scoped_id(actor, message_id)}")
    return entry.payload if entry is not None else None


def test_routes_exist_and_the_playground_is_not_served(stack):
    app = create_app(stack.build, approvers={})
    client = TestClient(app)
    paths = set(client.get("/openapi.json", headers=identity()).json()["paths"])
    assert {
        "/incident/invoke",
        "/incident/batch",
        "/incident/stream",
        "/incidents",
        "/incidents/{task_id}/timeline",
        "/incidents/{task_id}/approve",
        "/slo/{name}",
    } <= paths
    assert not any("playground" in path or "stream_log" in path for path in paths)
    assert client.get("/incident/playground/", headers=identity()).status_code == 404
    assert client.get("/docs", headers=identity()).status_code == 404


def test_the_openapi_document_needs_a_caller_identity(client):
    assert client.get("/openapi.json").status_code == 403
    assert client.get("/openapi.json", headers=identity(VIEWER_ARN)).status_code == 200


def test_the_system_is_built_on_first_use_only(stack):
    client = TestClient(create_app(stack.build, approvers={APPROVER_ARN: "on-call"}))
    assert stack.builds == 0
    client.get("/incidents", headers=identity())
    client.get("/incidents", headers=identity())
    assert stack.builds == 1


@pytest.mark.parametrize(
    "headers",
    [
        None,
        identity(VIEWER_ARN),
        {IDENTITY_HEADER: "not json"},
        {IDENTITY_HEADER: dumps({"authorizer": {"iam": {"userId": "AIDAEXAMPLE"}}})},
        {IDENTITY_HEADER: dumps(["list"])},
    ],
)
def test_approve_without_an_allowlisted_identity_is_forbidden(client, stack, headers):
    body = {"request_id": "approval:x"}
    response = client.post(f"/incidents/{TASK}/approve", json=body, headers=headers)
    assert response.status_code == 403
    assert stack.ledger.task_ids() == []


@pytest.mark.parametrize("endpoint", ["invoke", "stream"])
@pytest.mark.parametrize("headers", [None, identity(VIEWER_ARN)])
def test_every_langserve_endpoint_requires_an_approver(client, stack, endpoint, headers):
    response = client.post(f"/incident/{endpoint}", json={"input": alarm_input()}, headers=headers)
    assert response.status_code == 403
    assert stack.ledger.task_ids() == []


@pytest.mark.parametrize("headers", [None, identity(VIEWER_ARN)])
def test_batch_requires_an_approver(client, stack, headers):
    response = client.post("/incident/batch", json={"inputs": [alarm_input()]}, headers=headers)
    assert response.status_code == 403
    assert stack.ledger.task_ids() == []


@pytest.mark.parametrize(
    "path",
    [
        "/incidents",
        f"/incidents/{TASK}/timeline",
        f"/incidents/{TASK}/pending",
        f"/slo/{SLO}",
        "/autonomy",
    ],
)
def test_read_routes_require_a_caller_identity(client, path):
    assert client.get(path).status_code == 403
    assert client.get(path, headers={IDENTITY_HEADER: "{}"}).status_code == 403


def test_read_routes_serve_any_authenticated_caller(client):
    assert client.get("/incidents", headers=identity(VIEWER_ARN)).status_code == 200


def test_invoke_submits_as_the_mapped_approver(client, stack):
    response = invoke(client, alarm_input(), identity())
    assert response.status_code == 200
    output = response.json()["output"]
    assert output["task_id"] == TASK
    assert output["state"] == TaskState.INPUT_REQUIRED
    assert output["duplicate"] is False
    assert recorded_message(stack.ledger, TASK, "http-alarm-1")["sender"] == "on-call"
    assert any("reply_markup" in payload for _, payload in stack.sent)


def test_a_sender_in_the_body_is_refused(client, stack):
    response = invoke(client, alarm_input(sender="cloudwatch"), identity())
    assert response.status_code == 422
    assert stack.ledger.task_ids() == []


@pytest.mark.parametrize("task_id", [COMMAND_TASK, "slo:checkout-availability", "slo:"])
def test_reserved_task_ids_are_refused(client, stack, task_id):
    response = invoke(client, alarm_input(task_id=task_id), identity())
    assert response.status_code == 422
    assert stack.ledger.task_ids() == []


@pytest.mark.parametrize("task_id", ["operators", "inc-slo:x", "SLO:x"])
def test_task_ids_merely_resembling_reserved_ones_are_accepted(task_id):
    assert IncidentInput(task_id=task_id).task_id == task_id


def test_the_worker_and_the_api_share_the_reserved_task_ids():
    assert reserved_task(COMMAND_TASK)
    assert reserved_task("slo:any")
    assert not reserved_task("inc-any")


def test_a_client_cannot_configure_the_approver(client, stack):
    configured = {"configurable": {"approver": "commander"}}
    invoked = client.post(
        "/incident/invoke",
        json={"input": plain_input("inc-a", "m-a"), "config": configured},
        headers=identity(),
    )
    batched = client.post(
        "/incident/batch",
        json={"inputs": [plain_input("inc-b", "m-b")], "config": [configured]},
        headers=identity(),
    )
    assert invoked.status_code == 200
    assert batched.status_code == 200
    assert recorded_message(stack.ledger, "inc-a", "m-a")["sender"] == "on-call"
    assert recorded_message(stack.ledger, "inc-b", "m-b")["sender"] == "on-call"


@pytest.mark.parametrize("given", ["approval:forged", "notify:x", "telegram:7", "eventbridge:e"])
def test_caller_ids_cannot_claim_ids_other_doors_mint(client, stack, given):
    response = invoke(client, alarm_input(message_id=given), identity())
    assert response.status_code == 200
    assert stack.ledger.find(TASK, f"msg:{given}") is None
    assert recorded_message(stack.ledger, TASK, given)["id"] == f"http:msg:on-call:{given}"


def test_ids_of_different_approvers_and_routes_never_meet():
    assert scoped_id("on-call", "x") != scoped_id("lead", "x")
    assert not scoped_id("on-call", "approval:r").startswith(("http:approve:", "approval:"))


def test_approvers_with_a_colon_are_refused(stack):
    with pytest.raises(ValueError):
        create_app(stack.build, approvers={APPROVER_ARN: "on:call"})


def test_a_retried_submission_is_accepted_once(client, stack):
    first = invoke(client, plain_input("inc-a", "m-a"), identity())
    second = invoke(client, plain_input("inc-a", "m-a"), identity())
    assert first.json()["output"]["duplicate"] is False
    assert second.json()["output"]["duplicate"] is True
    messages = [e for e in stack.ledger.read("inc-a") if e.kind is EntryKind.MESSAGE]
    assert [e.payload["id"] for e in messages].count(scoped_id("on-call", "m-a")) == 1


@pytest.mark.parametrize("slo", [[SLO], {"name": SLO}, 7, None])
def test_a_non_string_slo_is_not_alarm_shaped(client, stack, slo):
    payload = alarm_input()
    payload["parts"][0]["data"]["slo"] = slo
    response = invoke(client, payload, identity())
    assert response.status_code == 200
    assert response.json()["output"]["task_id"] == TASK
    assert stack.ledger.read(f"slo:{SLO}") == []


def test_an_alarm_shaped_submission_joins_the_open_incident_of_its_slo(client, stack):
    invoke(client, alarm_input("inc-a", "m-a"), identity())
    response = invoke(client, alarm_input("inc-b", "m-b"), identity())
    assert response.json()["output"]["task_id"] == "inc-a"
    assert recorded_message(stack.ledger, "inc-a", "m-b")["sender"] == "on-call"
    assert not any(e.kind is EntryKind.TASK_STATE for e in stack.ledger.read("inc-b"))
    assert [i["task_id"] for i in client.get("/incidents", headers=identity()).json()] == ["inc-a"]


def test_batch_submits_every_input_as_the_approver(client, stack):
    response = client.post(
        "/incident/batch",
        json={"inputs": [plain_input("inc-a", "m-a"), plain_input("inc-b", "m-b")]},
        headers=identity(),
    )
    assert response.status_code == 200
    assert [o["task_id"] for o in response.json()["output"]] == ["inc-a", "inc-b"]
    assert recorded_message(stack.ledger, "inc-a", "m-a")["sender"] == "on-call"
    assert recorded_message(stack.ledger, "inc-b", "m-b")["sender"] == "on-call"


def test_stream_yields_the_timeline_rows_the_submission_recorded(client, stack):
    response = client.post("/incident/stream", json={"input": alarm_input()}, headers=identity())
    assert response.status_code == 200
    chunks = [
        loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: "
    ]
    rows = [chunk for chunk in chunks if isinstance(chunk, dict) and "seq" in chunk]
    expected = [row.model_dump(mode="json") for row in timeline(stack.ledger, TASK)]
    assert rows == expected
    assert rows[-1]["what"] == "state input-required"


def open_request(client, stack):
    invoke(client, alarm_input(), identity())
    (request,) = stack.worker.system.runtime.pending_requests(task_id=TASK)
    return request


def approve(client, body, headers=None):
    return client.post(f"/incidents/{TASK}/approve", json=body, headers=headers or identity())


def answers(ledger, act="approve"):
    return [
        e.payload
        for e in ledger.read(TASK)
        if e.kind is EntryKind.MESSAGE and e.payload["act"] == act
    ]


def test_approve_resumes_the_incident_as_the_approver(client, stack):
    request = open_request(client, stack)
    response = approve(client, {"request_id": request.id})
    assert response.status_code == 200
    assert response.json()["state"] == TaskState.COMPLETED
    assert response.json()["request_id"] == request.id
    assert stack.worker.system.runtime.pending_requests() == []
    replies = answers(stack.ledger)
    assert replies and all(reply["sender"] == "on-call" for reply in replies)


@pytest.mark.parametrize("body", [None, {}, {"decision": "approve"}, {"request_id": ""}])
def test_approve_must_name_the_request(client, stack, body):
    open_request(client, stack)
    assert approve(client, body).status_code == 422
    assert answers(stack.ledger) == []


def test_a_retried_approve_returns_the_recorded_outcome(client, stack):
    request = open_request(client, stack)
    first = approve(client, {"request_id": request.id})
    second = approve(client, {"request_id": request.id})
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json() == {**first.json(), "outbox": [], "duplicate": True}
    assert len({reply["id"] for reply in answers(stack.ledger)}) == 1


def test_a_retry_naming_the_first_request_never_answers_a_second(client, stack, monkeypatch):
    request = open_request(client, stack)
    approve(client, {"request_id": request.id})
    runtime = stack.worker.system.runtime
    later = request.model_copy(update={"id": "approval:second"})
    monkeypatch.setattr(runtime, "pending_requests", lambda task_id=None: [later])
    retry = approve(client, {"request_id": request.id})
    assert retry.status_code == 200
    assert retry.json()["request_id"] == request.id
    assert retry.json()["duplicate"] is True
    assert {reply["in_reply_to"] for reply in answers(stack.ledger)} == {request.id}


def test_approve_reads_only_the_named_task(client, stack, monkeypatch):
    request = open_request(client, stack)
    runtime = stack.worker.system.runtime
    original = runtime.pending_requests
    asked = []

    def spy(task_id=None):
        asked.append(task_id)
        return original(task_id=task_id)

    monkeypatch.setattr(runtime, "pending_requests", spy)
    approve(client, {"request_id": request.id})
    assert asked and all(task_id == TASK for task_id in asked)


def test_reject_denies_the_request(client, stack):
    request = open_request(client, stack)
    response = approve(client, {"request_id": request.id, "decision": "reject"})
    assert response.status_code == 200
    assert answers(stack.ledger, "reject")


def test_approve_naming_another_request_is_not_found(client, stack):
    open_request(client, stack)
    assert approve(client, {"request_id": "approval:other"}).status_code == 404
    assert answers(stack.ledger) == []


def test_approve_without_a_pending_request_is_not_found(client):
    assert approve(client, {"request_id": "approval:none"}).status_code == 404


def test_approve_only_answers_requests_addressed_to_the_approver(stack):
    client = TestClient(create_app(stack.build, approvers={APPROVER_ARN: "someone-else"}))
    request = open_request(client, stack)
    assert approve(client, {"request_id": request.id}).status_code == 404


def test_timeline_is_served_from_the_ledger(client, stack):
    invoke(client, alarm_input(), identity())
    response = client.get(f"/incidents/{TASK}/timeline", headers=identity(VIEWER_ARN))
    assert response.status_code == 200
    body = response.json()
    assert body["task_id"] == TASK
    assert body["state"] == TaskState.INPUT_REQUIRED
    assert body["rows"] == [row.model_dump(mode="json") for row in timeline(stack.ledger, TASK)]
    assert body["rows"]


def test_timeline_of_an_unknown_task_is_not_found(client):
    assert client.get("/incidents/nope/timeline", headers=identity()).status_code == 404


def test_incidents_lists_recent_incidents_with_their_state(client):
    invoke(client, alarm_input(), identity())
    response = client.get("/incidents", headers=identity(VIEWER_ARN))
    assert response.status_code == 200
    assert response.json() == [{"task_id": TASK, "slo": SLO, "state": "input-required"}]


def test_incidents_list_at_most_one_hundred(client):
    assert client.get("/incidents?limit=101", headers=identity()).status_code == 422
    assert client.get("/incidents?limit=0", headers=identity()).status_code == 422


def test_incidents_leave_out_the_operator_task(client, stack):
    stack.ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "cautious"})
    assert client.get("/incidents", headers=identity()).json() == []


def test_slo_reports_its_budget_status(client):
    response = client.get(f"/slo/{SLO}", headers=identity(VIEWER_ARN))
    assert response.status_code == 200
    body = response.json()
    assert body["slo"] == SLO
    assert {"budget_remaining", "burn_rate_1h", "fast_burn", "slow_burn"} <= set(body)


def test_unknown_slo_is_not_found(client):
    assert client.get("/slo/nope", headers=identity()).status_code == 404


def test_submissions_adopt_the_recorded_autonomy_first(client, stack):
    client.get("/incidents", headers=identity())
    stack.ledger.append(
        COMMAND_TASK, EntryKind.POLICY, {"autonomy": "cautious", "previous": "balanced", "by": "x"}
    )
    invoke(client, alarm_input(), identity())
    assert stack.worker.system.autonomy.current().name == "cautious"


def test_app_from_environ_reads_the_approver_allowlist(monkeypatch):
    monkeypatch.setenv(APPROVERS_ENV, dumps({APPROVER_ARN: "on-call"}))
    document = TestClient(app_from_environ()).get("/openapi.json", headers=identity())
    paths = document.json()["paths"]
    assert "/incidents/{task_id}/approve" in paths


@pytest.mark.parametrize("raw", [None, "not json", dumps(["x"]), dumps({APPROVER_ARN: ""})])
def test_app_from_environ_refuses_a_malformed_allowlist(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv(APPROVERS_ENV, raising=False)
    else:
        monkeypatch.setenv(APPROVERS_ENV, raw)
    with pytest.raises(ValueError, match=APPROVERS_ENV):
        app_from_environ()


def test_the_runnable_submits_nothing_without_a_server_set_approver(stack):
    runnable = IncidentRunnable(stack.build)
    with pytest.raises(PermissionError):
        runnable.invoke(alarm_input())
    with pytest.raises(PermissionError):
        list(runnable.stream(alarm_input(), {"configurable": {}}))
    assert stack.ledger.task_ids() == []


def test_pending_names_each_waiting_request_with_its_risk(client, stack):
    request = open_request(client, stack)
    response = client.get(f"/incidents/{TASK}/pending", headers=identity(VIEWER_ARN))
    assert response.status_code == 200
    [view] = response.json()
    assert view["request_id"] == request.id
    assert view["task_id"] == TASK
    assert view["recipient"] == "on-call"
    assert view["capability"] == "rollback"
    assert view["level"] == "high"
    assert {"likelihood", "severity", "score", "outcome", "args", "sender"} <= set(view)


def test_pending_of_a_task_without_requests_is_empty(client):
    assert client.get("/incidents/nope/pending", headers=identity()).json() == []


def test_pending_empties_once_the_request_is_answered(client, stack):
    request = open_request(client, stack)
    approve(client, {"request_id": request.id})
    assert client.get(f"/incidents/{TASK}/pending", headers=identity()).json() == []


def test_autonomy_reports_the_profile_of_the_app_config(client):
    response = client.get("/autonomy", headers=identity(VIEWER_ARN))
    assert response.status_code == 200
    assert response.json() == {
        "profile": "balanced",
        "outcomes": {
            "low": "allow",
            "medium": "notify",
            "high": "require-approval",
            "extreme": "deny",
        },
    }


def test_autonomy_reports_the_latest_recorded_change(client, stack):
    stack.ledger.append(
        COMMAND_TASK, EntryKind.POLICY, {"autonomy": "cautious", "previous": "balanced", "by": "x"}
    )
    stack.ledger.append(
        COMMAND_TASK, EntryKind.POLICY, {"autonomy": "bold", "previous": "cautious", "by": "y"}
    )
    assert client.get("/autonomy", headers=identity()).json()["profile"] == "bold"


def test_autonomy_reads_do_not_change_the_worker(client, stack):
    client.get("/incidents", headers=identity())
    stack.ledger.append(
        COMMAND_TASK, EntryKind.POLICY, {"autonomy": "cautious", "previous": "balanced", "by": "x"}
    )
    client.get("/autonomy", headers=identity())
    assert stack.worker.system.autonomy.current().name == "balanced"


def test_approve_and_answers_report_the_recorded_decision(client, stack):
    request = open_request(client, stack)
    first = approve(client, {"request_id": request.id, "decision": "reject"})
    assert first.json()["decision"] == "reject"
    retried = approve(client, {"request_id": request.id, "decision": "approve"})
    assert retried.json()["decision"] == "reject" and retried.json()["duplicate"] is True
    found = client.get(f"/incidents/{TASK}/answers/{request.id}", headers=identity())
    assert found.json()["decision"] == "reject"


def test_answers_route_reads_the_recorded_outcome_and_never_answers(client, stack):
    request = open_request(client, stack)
    path = f"/incidents/{TASK}/answers/{request.id}"
    assert client.get(path, headers=identity()).status_code == 404
    assert stack.worker.system.runtime.pending_requests()
    assert answers(stack.ledger) == []
    approve(client, {"request_id": request.id})
    found = client.get(path, headers=identity())
    assert found.status_code == 200
    assert found.json()["request_id"] == request.id
    assert found.json()["duplicate"] is True
    assert client.get(path, headers=identity(VIEWER_ARN)).status_code == 403
