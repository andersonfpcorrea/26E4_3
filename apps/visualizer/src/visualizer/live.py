"""The live incident room: a local web page that follows the deployed responder without flicker.

`python -m visualizer.live` serves one page on http://127.0.0.1:8600 and a small JSON API
behind it. The server holds the signed client (the operator's AWS identity, never sent to
the browser) and answers /api/state with everything the page draws: the incidents, the
selected incident's outcome, its pipeline of stages and the agents' activity in plain
English, the SLO's burn rates, the autonomy profile and the approvals waiting. /api/logs
answers the orders service's latest requests from CloudWatch Logs, cached for a few seconds
so a page polling it costs one small query at most every LOG_TTL seconds. The page polls
both and updates in place. An approval posted to /api/approve is sent on a background
thread, because the API resumes the incident inline and can hold the request for minutes.
"""

from collections import Counter, deque
from collections.abc import Callable
from json import JSONDecodeError, loads
from os import environ
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from threading import Lock, Thread
from time import time
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from incident_responder.inspection import InspectionClient, InspectionError
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from visualizer.remote import remote_client
from visualizer.room import activity, outcome, stages, thought
from visualizer.settings import settings_from

PAGE = Path(__file__).with_name("live.html")
HOST = "127.0.0.1"
PORT = 8600
LOG_TTL = 20.0
LOG_LINES = 6
LOG_WINDOW_MS = 180_000
HISTORY_POINTS = 720
STREAM_TTL = 3.0
STREAM_LINES = 40
STREAM_LOOKBACK_MS = 180_000
HISTORY_STEP_MS = 5_000
LOG_GROUP_ENV = "ORDERS_LOG_GROUP"
CHECKOUT_PATTERN = '{ $.endpoint = "POST /checkout" }'
QUIET = "incident -> cloudwatch error"
TOKEN_SLOT = "__ROOM_TOKEN__"
OFFLINE_ENV = "ROOM_OFFLINE"
OFFLINE_STEP_SECONDS = 4.0
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]


class Answer(BaseModel):
    """An approval decision posted by the page."""

    task_id: str
    request_id: str
    decision: Literal["approve", "reject"]


def state_of(client: InspectionClient, task: str | None, slo: str | None) -> dict[str, Any]:
    """Everything the page draws, read afresh from client; task picks the incident."""
    found = client.incidents()
    ids = [incident.task_id for incident in found]
    chosen = task if task in ids else (ids[0] if ids else None)
    selected = next((incident for incident in found if incident.task_id == chosen), None)
    watched = slo or (selected.slo if selected is not None else None)
    status = client.slo(watched) if watched is not None else None
    view = client.timeline(chosen) if chosen is not None else None
    pending = client.pending(chosen) if chosen is not None else []
    rows = [row for row in view.rows if row.what != QUIET] if view is not None else []
    links = list(view.links.values()) if view is not None else []
    current = view.state if view is not None else None
    return {
        "incidents": [incident.model_dump() for incident in found],
        "selected": chosen,
        "state": current,
        "outcome": outcome(rows, current, len(pending)),
        "stages": stages(rows, current, len(pending)),
        "activity": activity(rows),
        "count": len(rows),
        "slo": status.model_dump() if status is not None else None,
        "autonomy": client.autonomy().model_dump(),
        "pending": [request.model_dump() for request in pending],
        "trace": links[0] if links else None,
    }


Fetch = Callable[[int], list[tuple[int, str]]]


class LogTail:
    """The orders service's latest wide events, read through fetch at most once per ttl.

    fetch takes a start time in epoch milliseconds and answers (timestamp, message) pairs
    oldest first; messages that are not JSON wide events are skipped. A failing fetch is
    answered as an error the page shows, never raised.
    """

    def __init__(
        self, fetch: Fetch | None, ttl: float = LOG_TTL, clock: Callable[[], float] = time
    ):
        """Tail fetch, refreshing at most every ttl seconds of clock."""
        self._fetch = fetch
        self._ttl = ttl
        self._clock = clock
        self._lock = Lock()
        self._at = float("-inf")
        self._last: dict[str, Any] = {"lines": [], "error": None}

    def read(self) -> dict[str, Any]:
        """The latest LOG_LINES requests, newest first, or the error that prevented reading."""
        if self._fetch is None:
            return {"lines": [], "error": "no log group configured"}
        with self._lock:
            now = self._clock()
            if now - self._at < self._ttl:
                return self._last
            self._at = now
            try:
                found = self._fetch(int(now * 1000) - LOG_WINDOW_MS)
                lines = [line for stamp, text in found if (line := _wide(stamp, text))]
                self._last = {
                    "lines": lines[-LOG_LINES:][::-1],
                    "summary": _summary(lines),
                    "minutes": _minutes(lines),
                    "error": None,
                }
            except Exception as error:
                self._last = {"lines": [], "error": f"{type(error).__name__}: {error}"}
            return self._last


def _p95(durations: list[float]) -> float | None:
    """The 95th percentile of durations by nearest rank, None when there are none."""
    if not durations:
        return None
    ordered = sorted(durations)
    return ordered[max(0, -(-95 * len(ordered) // 100) - 1)]


def _figures(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Requests, errors (5xx), error rate and p95 latency of lines."""
    errors = sum(1 for line in lines if isinstance(line["status"], int) and line["status"] >= 500)
    durations = [
        line["duration_ms"] for line in lines if isinstance(line["duration_ms"], int | float)
    ]
    return {
        "requests": len(lines),
        "errors": errors,
        "error_rate": errors / len(lines) if lines else 0.0,
        "p95_ms": _p95(durations),
    }


def _summary(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The whole window's figures, requests per second and how many requests each build served."""
    span = (lines[-1]["at"] - lines[0]["at"]) / 1000 if len(lines) > 1 else 0
    return {
        **_figures(lines),
        "per_second": len(lines) / span if span > 0 else 0.0,
        "builds": dict(Counter(str(line["build"]) for line in lines)),
    }


def _minutes(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The window's figures per wall-clock minute, oldest first, with the builds that served it."""
    buckets: dict[int, list[dict[str, Any]]] = {}
    for line in lines:
        buckets.setdefault(line["at"] // 60_000 * 60_000, []).append(line)
    return [
        {
            "minute": minute,
            **_figures(group),
            "builds": sorted({str(line["build"]) for line in group}),
        }
        for minute, group in sorted(buckets.items())
    ]


class RequestStream:
    """The newest requests of every route, read incrementally from the orders log group.

    Each read at most every ttl seconds fetches only events newer than the last one seen
    (the first read looks back STREAM_LOOKBACK_MS) and keeps the newest keep of them, newest
    first, so the page can show a live request log without rereading the window.
    """

    def __init__(
        self,
        fetch: Fetch | None,
        ttl: float = STREAM_TTL,
        clock: Callable[[], float] = time,
        keep: int = STREAM_LINES,
        background: bool = False,
    ) -> None:
        """Stream over fetch, refreshing at most every ttl seconds, on a thread if background."""
        self._fetch = fetch
        self._ttl = ttl
        self._clock = clock
        self._keep = keep
        self._window: deque[dict[str, Any]] = deque()
        self._lock = Lock()
        self._at = float("-inf")
        self._since: int | None = None
        self._error: str | None = None
        self._busy = False
        self._background = background

    def read(self) -> dict[str, Any]:
        """The kept requests, newest first, with the window's figures and any fetch error.

        A stale stream starts one fetch on a background thread and answers at once with
        what it already holds, so a slow CloudWatch read never holds up the page.
        """
        if self._fetch is None:
            return {"lines": [], "error": "no log group configured"}
        with self._lock:
            now = self._clock()
            if now - self._at >= self._ttl and not self._busy:
                self._at = now
                self._busy = True
                if self._background:
                    Thread(target=self._refresh, args=(now,), daemon=True).start()
                else:
                    self._lock.release()
                    try:
                        self._refresh(now)
                    finally:
                        self._lock.acquire()
            horizon = int(self._clock() * 1000) - LOG_WINDOW_MS
            while self._window and self._window[-1]["at"] < horizon:
                self._window.pop()
            ordered = list(reversed(self._window))
            return {
                "lines": list(self._window)[: self._keep],
                "summary": _summary(ordered),
                "minutes": _minutes(ordered),
                "error": self._error,
            }

    def _refresh(self, now: float) -> None:
        """Fetch the events newer than the last one seen and add them to the window."""
        start = self._since if self._since is not None else int(now * 1000) - STREAM_LOOKBACK_MS
        try:
            found = self._fetch(start) if self._fetch is not None else []
            error = None
        except Exception as failure:
            found, error = [], f"{type(failure).__name__}: {failure}"
        with self._lock:
            for stamp, text in found:
                line = _wide(stamp, text)
                if line is not None:
                    self._window.appendleft(line)
                self._since = max(self._since or 0, stamp + 1)
            if self._since is None and error is None:
                self._since = start
            self._error = error
            self._busy = False


def _wide(stamp: int, text: str) -> dict[str, Any] | None:
    """The fields of one wide event the room shows, or None for any other log line."""
    try:
        event = loads(text)
    except (JSONDecodeError, TypeError):
        return None
    if not isinstance(event, dict) or "status" not in event:
        return None
    return {
        "at": stamp,
        "status": event.get("status"),
        "endpoint": event.get("endpoint"),
        "method": event.get("method"),
        "tier": event.get("customer_tier"),
        "request_id": event.get("request_id"),
        "build": event.get("build_id"),
        "version": event.get("function_version"),
        "duration_ms": event.get("duration_ms"),
        "error": event.get("error") or event.get("fault_flags") or None,
    }


def cloudwatch_fetch(region: str | None, pattern: str | None = CHECKOUT_PATTERN) -> Fetch | None:
    """A fetch over the orders log group: ORDERS_LOG_GROUP, else found in the OrdersTarget stack.

    pattern filters the events (the checkout requests by default; None reads every line).
    None when the group cannot be found, so the room still runs without logs.
    """
    import boto3

    session = boto3.Session(region_name=region)
    group = environ.get(LOG_GROUP_ENV)
    if not group:
        try:
            resources = session.client("cloudformation").describe_stack_resources(
                StackName="OrdersTarget"
            )["StackResources"]
        except Exception as error:
            print(f"orders log group not found: {error}")
            return None
        group = next(
            (
                item["PhysicalResourceId"]
                for item in resources
                if item["ResourceType"] == "AWS::Logs::LogGroup"
                and item["LogicalResourceId"].startswith("OrdersLogs")
            ),
            None,
        )
    if group is None:
        return None
    logs = session.client("logs")

    def fetch(start: int) -> list[tuple[int, str]]:
        """Every wide event of group since start, following at most five pages."""
        found: list[tuple[int, str]] = []
        args: dict[str, Any] = {
            "logGroupName": group,
            "startTime": start,
        }
        if pattern:
            args["filterPattern"] = pattern
        for _ in range(20):
            page = logs.filter_log_events(**args)
            found.extend((event["timestamp"], event["message"]) for event in page["events"])
            if "nextToken" not in page:
                break
            args["nextToken"] = page["nextToken"]
        return sorted(found)

    return fetch


def app_for(
    client: InspectionClient,
    slo: str | None = None,
    token: str | None = None,
    logs: LogTail | None = None,
    postmortems: Callable[[str], str | None] | None = None,
    postmortem_list: Callable[[], list[str]] | None = None,
    stream: RequestStream | None = None,
    stamps: Callable[[str], dict[int, dict[str, Any]]] | None = None,
) -> FastAPI:
    """The page and its API over client, the API answering only callers holding token.

    The page carries a token minted per launch (or the one given) and sends it on every
    API call; with the host allowlist this keeps other web pages, including DNS-rebinding
    ones, from reading the incident or answering an approval through this server.
    """
    secret = token or token_urlsafe(32)
    tail = logs or LogTail(None)
    history: deque[dict[str, float]] = deque(maxlen=HISTORY_POINTS)
    app = FastAPI(title="Incident room")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    def check(given: str | None) -> None:
        """Refuse a call without the launch token."""
        if given is None or not compare_digest(given, secret):
            raise HTTPException(status_code=403, detail="missing or wrong room token")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        """The incident room page, carrying the launch token."""
        return PAGE.read_text().replace(TOKEN_SLOT, secret)

    @app.get("/api/state")
    def state(task: str | None = None, x_room_token: str | None = Header(None)) -> dict[str, Any]:
        """The current state, or the error the responder answered."""
        check(x_room_token)
        try:
            found = state_of(client, task, slo)
        except InspectionError as error:
            return {"error": str(error), "history": list(history)}
        if stamps is not None and found.get("selected") and found.get("activity"):
            try:
                entries = stamps(found["selected"])
                for event in found["activity"]:
                    entry = entries.get(event["seq"]) or {}
                    event["at"] = entry.get("at")
                    event["thought"] = entry.get("thought")
            except Exception as error:
                print(f"ledger times unavailable: {error}")
        status = found.get("slo") or {}
        now = int(time() * 1000)
        if "burn_rate_5m" in status and (not history or now - history[-1]["t"] >= HISTORY_STEP_MS):
            history.append(
                {"t": now, "b5": status["burn_rate_5m"] or 0.0, "b1": status["burn_rate_1h"] or 0.0}
            )
        return {**found, "history": list(history)}

    @app.get("/api/logs")
    def recent(x_room_token: str | None = Header(None)) -> dict[str, Any]:
        """The orders service's latest requests, newest first."""
        check(x_room_token)
        return tail.read()

    @app.get("/api/stream")
    def requests(x_room_token: str | None = Header(None)) -> dict[str, Any]:
        """The newest requests of every route of the orders service, newest first."""
        check(x_room_token)
        return (stream or RequestStream(None)).read()

    @app.get("/api/postmortems")
    def every_postmortem(x_room_token: str | None = Header(None)) -> dict[str, Any]:
        """The incidents that have a saved postmortem, newest first by their task id's time."""
        check(x_room_token)
        if postmortem_list is None:
            return {"tasks": []}
        try:
            tasks = postmortem_list()
        except Exception as error:
            return {"tasks": [], "error": f"{type(error).__name__}: {error}"}
        return {"tasks": sorted(tasks, key=lambda task: task.rsplit("-", 3)[-3:], reverse=True)}

    @app.get("/api/postmortem")
    def postmortem(task: str, x_room_token: str | None = Header(None)) -> dict[str, str | None]:
        """The postmortem the reporter agent saved for task, or None while there is none."""
        check(x_room_token)
        if postmortems is None:
            return {"text": None}
        try:
            return {"text": postmortems(task)}
        except Exception as error:
            return {"text": None, "error": f"{type(error).__name__}: {error}"}

    @app.post("/api/approve")
    def approve(answer: Answer, x_room_token: str | None = Header(None)) -> dict[str, str]:
        """Send answer on a background thread when it names a request the incident waits on."""
        check(x_room_token)
        try:
            waiting = {request.request_id for request in client.pending(answer.task_id)}
        except InspectionError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        if answer.request_id not in waiting:
            raise HTTPException(status_code=409, detail="that request is not pending")
        Thread(
            target=_send, args=(client, answer), daemon=True, name=f"approve-{answer.request_id}"
        ).start()
        return {"sent": answer.decision}

    return app


def _send(client: InspectionClient, answer: Answer) -> None:
    """Post answer to the responder; a failure is printed, the Ledger keeps the outcome."""
    try:
        client.approve(answer.task_id, answer.request_id, answer.decision)
    except InspectionError as error:
        print(f"approval of {answer.request_id} failed: {error}")


def knowledge_postmortems(
    region: str | None,
) -> tuple[Callable[[str], str | None], Callable[[], list[str]]] | None:
    """A reader and a lister of saved postmortems from the knowledge table, None if not found.

    The reporter stores each postmortem as chunks under `agent/postmortem-<task id>`; the
    reader joins them in order.
    """
    import boto3

    session = boto3.Session(region_name=region)
    try:
        resources = session.client("cloudformation").describe_stack_resources(
            StackName="IncidentAgent"
        )["StackResources"]
    except Exception as error:
        print(f"knowledge table not found: {error}")
        return None
    table = next(
        (
            item["PhysicalResourceId"]
            for item in resources
            if item["ResourceType"] == "AWS::DynamoDB::Table"
            and item["LogicalResourceId"].startswith("Knowledge")
        ),
        None,
    )
    if table is None:
        return None
    dynamo = session.client("dynamodb")

    def read(task_id: str) -> str | None:
        """The postmortem text of task_id, or None when the reporter has not saved one."""
        found = dynamo.query(
            TableName=table,
            KeyConditionExpression="pk = :pk",
            ExpressionAttributeValues={":pk": {"S": f"agent/postmortem-{task_id}"}},
            ProjectionExpression="sk, #t",
            ExpressionAttributeNames={"#t": "text"},
        )["Items"]
        chunks = sorted(
            (item for item in found if item["sk"]["S"].startswith("chunk#") and "text" in item),
            key=lambda item: int(item["sk"]["S"].removeprefix("chunk#") or 0),
        )
        return "".join(item["text"]["S"] for item in chunks) or None

    def listing() -> list[str]:
        """Every task id with a saved postmortem."""
        prefix = "agent/postmortem-"
        tasks: list[str] = []
        args: dict[str, Any] = {
            "TableName": table,
            "FilterExpression": "begins_with(pk, :p) AND sk = :first",
            "ExpressionAttributeValues": {":p": {"S": prefix}, ":first": {"S": "chunk#0"}},
            "ProjectionExpression": "pk",
        }
        while True:
            page = dynamo.scan(**args)
            tasks.extend(item["pk"]["S"].removeprefix(prefix) for item in page["Items"])
            if "LastEvaluatedKey" not in page:
                return tasks
            args["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    return read, listing


def ledger_stamps(region: str | None) -> Callable[[str], dict[int, dict[str, Any]]] | None:
    """A reader of each Ledger entry's time and, for messages, what the agent said, by seq.

    Entries never change once written, so each task's times are cached and only entries
    after the last one seen are read again. None when the Ledger table is not found.
    """
    import boto3

    session = boto3.Session(region_name=region)
    try:
        resources = session.client("cloudformation").describe_stack_resources(
            StackName="IncidentAgent"
        )["StackResources"]
    except Exception as error:
        print(f"ledger table not found: {error}")
        return None
    table = next(
        (
            item["PhysicalResourceId"]
            for item in resources
            if item["ResourceType"] == "AWS::DynamoDB::Table"
            and item["LogicalResourceId"].startswith("Ledger")
        ),
        None,
    )
    if table is None:
        return None
    dynamo = session.client("dynamodb")
    known: dict[str, dict[int, dict[str, Any]]] = {}

    def read(task_id: str) -> dict[int, dict[str, Any]]:
        """The recorded_at and the agent's words of every entry of task_id, keyed by seq."""
        times = known.setdefault(task_id, {})
        after = max(times, default=0)
        args: dict[str, Any] = {
            "TableName": table,
            "KeyConditionExpression": "pk = :pk AND sk > :after",
            "ExpressionAttributeValues": {":pk": {"S": task_id}, ":after": {"N": str(after)}},
            "ProjectionExpression": "sk, recorded_at, payload",
        }
        while True:
            page = dynamo.query(**args)
            for item in page["Items"]:
                if "recorded_at" in item:
                    said = None
                    try:
                        said = thought(loads(item.get("payload", {}).get("S", "{}")))
                    except (JSONDecodeError, TypeError, AttributeError):
                        said = None
                    times[int(item["sk"]["N"])] = {"at": item["recorded_at"]["S"], "thought": said}
            if "LastEvaluatedKey" not in page:
                return times
            args["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    return read


class _Serialized:
    """An inspection client whose calls run one at a time, for a client that is not thread-safe."""

    def __init__(self, client: Any, lock: Lock) -> None:
        """Wrap client so every call holds lock."""
        self._client = client
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        """The client's attribute, callables wrapped to hold the lock."""
        value = getattr(self._client, name)
        if not callable(value):
            return value

        def call(*args: Any, **kwargs: Any) -> Any:
            """Call the wrapped method under the lock."""
            with self._lock:
                return value(*args, **kwargs)

        return call


def offline_postmortems(
    session: Any,
) -> tuple[Callable[[str], str | None], Callable[[], list[str]]]:
    """A reader and a lister of the postmortems the offline scenario saved in memory."""
    prefix = "agent/postmortem-"
    knowledge = session.knowledge

    def read(task_id: str) -> str | None:
        """The offline postmortem of task_id, or None."""
        return knowledge.text(f"{prefix}{task_id}")

    def listing() -> list[str]:
        """Every offline task with a saved postmortem."""
        return [doc_id.removeprefix(prefix) for doc_id in knowledge.ids(prefix)]

    return read, listing


def offline_room(step_minutes: int = 10) -> tuple[Any, str, Callable[[], None], Any]:
    """The offline bad-deploy incident for the room: client, SLO, step function and session.

    The scenario runs in process with scripted models over the simulated orders service, no
    AWS and no keys; each step moves its clock towards the alarm and then raises it, after
    which the agents investigate and wait for the approval the room can answer.
    """
    from visualizer.offline import OfflineSession

    session = OfflineSession(step_minutes=step_minutes)
    lock = Lock()

    def step() -> None:
        """Advance the scenario by one step."""
        with lock:
            session.advance()

    return _Serialized(session.client, lock), session.slo, step, session


def _autoplay(step: Callable[[], None], every: float) -> None:
    """Advance the offline scenario every few seconds, forever, on a daemon thread."""
    from time import sleep

    def loop() -> None:
        """Step, then wait."""
        while True:
            sleep(every)
            step()

    Thread(target=loop, daemon=True, name="offline-autoplay").start()


def main() -> None:
    """Serve the incident room over the API that API_URL names, or offline with ROOM_OFFLINE."""
    from uvicorn import run

    settings = settings_from(environ)
    if environ.get(OFFLINE_ENV):
        client, slo, step, session = offline_room()
        _autoplay(step, OFFLINE_STEP_SECONDS)
        notes, listing = offline_postmortems(session)
        print(f"Incident room (offline scenario): http://{HOST}:{PORT}")
        run(
            app_for(client, slo, postmortems=notes, postmortem_list=listing),
            host=HOST,
            port=PORT,
            log_level="warning",
        )
        return
    if settings.api_url is None:
        raise SystemExit("set API_URL to the IncidentAgent ApiUrl stack output")
    client = remote_client(settings.api_url, region=settings.region)
    print(f"Incident room: http://{HOST}:{PORT}")
    tail = LogTail(cloudwatch_fetch(settings.region))
    notes, listing = knowledge_postmortems(settings.region) or (None, None)
    live = RequestStream(cloudwatch_fetch(settings.region), background=True)
    run(
        app_for(
            client,
            settings.slo,
            logs=tail,
            postmortems=notes,
            postmortem_list=listing,
            stream=live,
            stamps=ledger_stamps(settings.region),
        ),
        host=HOST,
        port=PORT,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
