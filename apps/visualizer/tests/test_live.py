from fastapi.testclient import TestClient
from incident_responder.inspection import AutonomyView, IncidentView, PendingView
from visualizer.live import LogTail, app_for

TOKEN = "t0ken"


class _Client:
    def __init__(self) -> None:
        self.approved: list[tuple[str, str, str]] = []

    def incidents(self, limit: int = 20) -> list[IncidentView]:
        return [IncidentView(task_id="inc-1", slo=None, state="input-required")]

    def slo(self, name: str):
        return None

    def timeline(self, task_id: str):
        return None

    def pending(self, task_id: str) -> list[PendingView]:
        return [
            PendingView(
                request_id="req-1", task_id=task_id, sender="remediator", recipient="on-call"
            )
        ]

    def autonomy(self) -> AutonomyView:
        return AutonomyView(profile="cautious", outcomes={"low": "notify"})

    def approve(self, task_id: str, request_id: str, decision: str):
        self.approved.append((task_id, request_id, decision))


def _room() -> tuple[TestClient, _Client]:
    client = _Client()
    return TestClient(app_for(client, token=TOKEN), base_url="http://127.0.0.1"), client


def test_the_page_carries_the_launch_token() -> None:
    http, _ = _room()
    assert TOKEN in http.get("/").text


def test_the_api_refuses_calls_without_the_token() -> None:
    http, _ = _room()
    assert http.get("/api/state").status_code == 403
    assert http.get("/api/state", headers={"x-room-token": "nope"}).status_code == 403
    assert http.get("/api/state", headers={"x-room-token": TOKEN}).json()["selected"] == "inc-1"


def test_a_foreign_host_is_refused() -> None:
    http = TestClient(app_for(_Client(), token=TOKEN), base_url="http://evil.example")
    assert http.get("/").status_code == 400


def test_only_a_pending_request_is_answered_and_only_approve_or_reject() -> None:
    http, client = _room()
    auth = {"x-room-token": TOKEN}
    body = {"task_id": "inc-1", "request_id": "req-1", "decision": "approve"}
    assert (
        http.post("/api/approve", json={**body, "request_id": "other"}, headers=auth).status_code
        == 409
    )
    assert (
        http.post("/api/approve", json={**body, "decision": "maybe"}, headers=auth).status_code
        == 422
    )
    assert http.post("/api/approve", json=body).status_code == 403
    assert http.post("/api/approve", json=body, headers=auth).json() == {"sent": "approve"}


def test_the_log_tail_keeps_wide_events_newest_first_and_caches() -> None:
    calls: list[int] = []
    now = [1000.0]

    def fetch(start: int) -> list[tuple[int, str]]:
        calls.append(start)
        return [
            (1, "START RequestId: x"),
            (2, '{"status": 200, "build_id": "v41", "duration_ms": 9, "fault_flags": ""}'),
            (3, '{"status": 500, "build_id": "v42", "duration_ms": 12, "fault_flags": "bad"}'),
        ]

    tail = LogTail(fetch, ttl=10, clock=lambda: now[0])
    lines = tail.read()["lines"]
    assert [line["status"] for line in lines] == [500, 200]
    assert lines[0]["error"] == "bad"
    assert lines[1]["error"] is None
    tail.read()
    assert len(calls) == 1
    now[0] += 11
    tail.read()
    assert len(calls) == 2


def test_a_failing_log_fetch_is_reported_not_raised() -> None:
    def fetch(start: int) -> list[tuple[int, str]]:
        raise RuntimeError("AccessDenied")

    assert LogTail(fetch).read() == {"lines": [], "error": "RuntimeError: AccessDenied"}


def test_the_logs_endpoint_needs_the_token() -> None:
    tail = LogTail(lambda start: [(5, '{"status": 200}')])
    http = TestClient(app_for(_Client(), token=TOKEN, logs=tail), base_url="http://127.0.0.1")
    assert http.get("/api/logs").status_code == 403
    assert (
        http.get("/api/logs", headers={"x-room-token": TOKEN}).json()["lines"][0]["status"] == 200
    )


def test_the_state_carries_the_outcome_and_activity() -> None:
    http, _ = _room()
    state = http.get("/api/state", headers={"x-room-token": TOKEN}).json()
    assert state["outcome"]["tone"] == "running"
    assert state["activity"] == []


def test_traffic_is_summed_per_minute_with_error_rate_latency_and_builds() -> None:
    events = [
        (
            60_000 + i,
            f'{{"status": {500 if i < 2 else 200}, "duration_ms": {i}, "build_id": "v42"}}',
        )
        for i in range(10)
    ] + [(120_000, '{"status": 200, "duration_ms": 3, "build_id": "v41"}')]
    traffic = LogTail(lambda start: events, clock=lambda: 180.0).read()
    assert traffic["summary"]["requests"] == 11
    assert traffic["summary"]["errors"] == 2
    assert traffic["summary"]["builds"] == {"v42": 10, "v41": 1}
    first, second = traffic["minutes"]
    assert (first["minute"], first["requests"], first["errors"]) == (60_000, 10, 2)
    assert first["error_rate"] == 0.2 and first["p95_ms"] == 9
    assert (second["requests"], second["builds"]) == (1, ["v41"])


def test_the_room_keeps_burn_history_across_page_loads() -> None:
    class _Burning(_Client):
        def slo(self, name: str):
            from types import SimpleNamespace

            status = SimpleNamespace(burn_rate_5m=20.0, burn_rate_1h=15.0)
            status.model_dump = lambda: {"burn_rate_5m": 20.0, "burn_rate_1h": 15.0}
            return status

    http = TestClient(app_for(_Burning(), slo="checkout", token=TOKEN), base_url="http://127.0.0.1")
    auth = {"x-room-token": TOKEN}
    http.get("/api/state", headers=auth)
    history = http.get("/api/state", headers=auth).json()["history"]
    assert history[0]["b5"] == 20.0 and history[0]["b1"] == 15.0


def test_the_postmortem_of_an_incident_is_served_from_the_knowledge_base() -> None:
    asked: list[str] = []

    def postmortems(task_id: str) -> str | None:
        asked.append(task_id)
        return "# Summary\nRolled back v42." if task_id == "inc-1" else None

    http = TestClient(
        app_for(_Client(), token=TOKEN, postmortems=postmortems), base_url="http://127.0.0.1"
    )
    auth = {"x-room-token": TOKEN}
    assert http.get("/api/postmortem", params={"task": "inc-1"}).status_code == 403
    found = http.get("/api/postmortem", params={"task": "inc-1"}, headers=auth).json()
    assert found == {"text": "# Summary\nRolled back v42."}
    assert http.get("/api/postmortem", params={"task": "x"}, headers=auth).json() == {"text": None}


def test_the_request_stream_keeps_the_newest_requests_and_reads_only_what_is_new() -> None:
    from visualizer.live import RequestStream

    starts: list[int] = []
    batches = [
        [(1_000, '{"status": 200, "method": "GET", "endpoint": "GET /catalog", "duration_ms": 3}')],
        [
            (
                2_000,
                '{"status": 500, "method": "POST", "build_id": "v42"}',
            )
        ],
    ]

    def fetch(start: int) -> list[tuple[int, str]]:
        starts.append(start)
        return batches.pop(0) if batches else []

    now = [10.0]
    stream = RequestStream(fetch, ttl=3, clock=lambda: now[0], keep=40)
    first = stream.read()["lines"]
    now[0] = 14.0
    second = stream.read()["lines"]
    assert [line["status"] for line in first] == [200]
    assert [line["status"] for line in second] == [500, 200]
    assert starts[1] == 1_001


def test_each_agent_step_carries_the_time_the_ledger_recorded_it() -> None:
    class _Told(_Client):
        def timeline(self, task_id: str):
            from types import SimpleNamespace

            from incident_responder.timeline import Row

            rows = [
                Row(seq=1, kind="message", who="cloudwatch", what="cloudwatch -> incident request")
            ]
            return SimpleNamespace(rows=rows, links={}, state="working")

    http = TestClient(
        app_for(
            _Told(),
            token=TOKEN,
            stamps=lambda task: {1: {"at": "2026-12-14T23:45:17.5+00:00", "thought": "x"}},
        ),
        base_url="http://127.0.0.1",
    )
    found = http.get("/api/state", headers={"x-room-token": TOKEN}).json()["activity"]
    assert found[0]["at"] == "2026-12-14T23:45:17.5+00:00"


def test_every_saved_postmortem_is_listed_newest_first() -> None:
    http = TestClient(
        app_for(
            _Client(),
            token=TOKEN,
            postmortem_list=lambda: ["inc-a-2026-12-14T10:00", "inc-b-2026-12-14T12:00"],
        ),
        base_url="http://127.0.0.1",
    )
    auth = {"x-room-token": TOKEN}
    assert http.get("/api/postmortems").status_code == 403
    listed = http.get("/api/postmortems", headers=auth).json()["tasks"]
    assert listed == ["inc-b-2026-12-14T12:00", "inc-a-2026-12-14T10:00"]


def test_the_stream_also_sums_the_window_per_minute() -> None:
    from visualizer.live import RequestStream

    events = [
        (
            60_000 + i,
            f'{{"status": {500 if i < 3 else 200}, "duration_ms": {i}, "build_id": "v42"}}',
        )
        for i in range(10)
    ]
    found = RequestStream(lambda start: events, clock=lambda: 90.0).read()
    assert found["summary"]["requests"] == 10 and found["summary"]["errors"] == 3
    assert found["minutes"][0]["minute"] == 60_000 and found["minutes"][0]["error_rate"] == 0.3


def test_the_offline_room_plays_the_scenario_up_to_the_approval() -> None:
    from visualizer.live import offline_room

    client, slo, step, _ = offline_room(step_minutes=60)
    for _ in range(3):
        step()
    http = TestClient(app_for(client, slo, token=TOKEN), base_url="http://127.0.0.1")
    found = http.get("/api/state", headers={"x-room-token": TOKEN}).json()
    assert found["selected"] == "offline-bad-deploy"
    assert found["pending"]
