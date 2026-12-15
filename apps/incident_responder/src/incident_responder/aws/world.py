"""The deployed orders service as a World: Logs Insights, CloudWatch metrics, Lambda and SSM.

Each adapter gives its protocol the semantics of the simulation, so capabilities and BubbleUp
run unchanged:

- Events are the wide-event log lines (`message` = "request") of the function's log group,
  read with Logs Insights and typed back into the simulation's shapes: numbers as int,
  `cold_start` as bool, an omitted `error_type` or `build_id` as None and an omitted
  `fault_flags` as "". A filter matches when the field rendered with str equals its value,
  so "None" matches an absent field and a value no event can carry matches nothing.
- Metrics sum the service's `GoodEvents` and `TotalEvents` (namespace `Orders/SLI`,
  dimension `Slo`) over each window.
- Deploys are the function's published versions (description `build <id>`); the one serving
  is the alias target, and rollback moves the alias.
- Flags, the deploy freeze and the concurrency cap live in the service's SSM JSON document.

Every adapter serves only the services that own an SLO: others have no deploys and no flags,
and changing them raises LookupError.
"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from json import JSONDecodeError, dumps, loads
from math import ceil, floor
from re import fullmatch
from time import sleep as sleep_seconds
from typing import Any

from boto3 import client
from botocore.exceptions import ClientError

from incident_responder.budget import Counts, WindowCounts
from incident_responder.config import SloFile, SloSpec
from incident_responder.world import DIMENSIONS, Deploy, World

NAMESPACE = "Orders/SLI"
DIMENSION = "Slo"
GOOD_METRIC = "GoodEvents"
TOTAL_METRIC = "TotalEvents"
MAX_QUERY_ROWS = 10_000
QUERY_TIMEOUT_SECONDS = 15.0
QUERY_POLL_SECONDS = 1.0
VERIFY_POLL_SECONDS = 30.0
VERIFY_MAX_WAIT_SECONDS = 360.0
INGESTION_SECONDS = 60.0
CAP_FLAG = "concurrency_cap"
FREEZE_FLAG = "deploy_freeze"
UNKNOWN_BUILD = "unknown"
ABANDONED_KEY = "abandoned_builds"
MAX_ABANDONED_BUILDS = 32
RESERVED_KEYS = frozenset({ABANDONED_KEY})
INTEGER_FIELDS = frozenset({"status", "duration_ms", "ddb_latency_ms"})
BOOLEAN_FIELD = "cold_start"
DEFAULTS: Mapping[str, Any] = {"fault_flags": ""}
PENDING = frozenset({"Scheduled", "Running"})
COUNT_ALIAS = "request_count"

Clock = Callable[[], float]
Sleep = Callable[[float], None]


class NothingMatches(Exception):
    """A filter value that no wide event can carry."""


def _services(slos: SloFile) -> frozenset[str]:
    """The services that own an SLO: the only ones the adapters observe and change."""
    return frozenset(spec.service for spec in slos.slos)


def _known(services: frozenset[str], service: str) -> None:
    """Raise LookupError unless service owns an SLO."""
    if service not in services:
        raise LookupError(f"unknown service {service}")


def _field(name: str) -> str:
    """Return name when it is a wide-event dimension, else raise ValueError."""
    if name not in DIMENSIONS:
        raise ValueError(f"unknown event field {name!r} (known: {', '.join(DIMENSIONS)})")
    return name


def _quoted(value: str) -> str:
    """A Logs Insights string literal of value; line breaks and control characters are refused."""
    if any(ord(character) < 32 for character in value):
        raise ValueError("filter values must not contain line breaks or control characters")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def condition(name: str, value: str) -> str:
    """The Logs Insights condition matching events whose field rendered with str is value.

    Integer fields match only their canonical decimal form and `cold_start` only "True" or
    "False" (Logs Insights stores JSON booleans as 1 and 0); any other value raises
    NothingMatches. "None" matches an absent field. Unknown fields and values with line
    breaks raise ValueError, so no caller input reaches the query unescaped.
    """
    field = _field(name)
    if field in INTEGER_FIELDS:
        if not fullmatch(r"-?(0|[1-9][0-9]*)", value):
            raise NothingMatches(value)
        return f"{field} = {value}"
    if field == BOOLEAN_FIELD:
        if value not in ("True", "False"):
            raise NothingMatches(value)
        return f"{field} = {int(value == 'True')}"
    if value == "None":
        return f"not ispresent({field})"
    return f"{field} = {_quoted(value)}"


def _typed(field: str, value: str | None) -> Any:
    """A field read back from Logs Insights in the type the simulation gives it."""
    if value is None:
        return DEFAULTS.get(field)
    if field in INTEGER_FIELDS:
        return round(float(value))
    if field == BOOLEAN_FIELD:
        return value.lower() in ("1", "true")
    return value


class TruncatedQuery(RuntimeError):
    """More events match a query than Logs Insights can return within the query bound."""


def _text(conditions: Sequence[str], groups: Sequence[str], rows: int) -> str:
    """The Logs Insights query of request events meeting conditions, raw or counted by groups."""
    lines = ['filter message = "request"']
    if conditions:
        lines.append("filter " + " and ".join(conditions))
    if groups:
        lines += [
            f"stats count(*) as {COUNT_ALIAS} by {', '.join(groups)}",
            f"sort {COUNT_ALIAS} desc",
        ]
    else:
        lines = [f"fields @timestamp, {', '.join(DIMENSIONS)}", *lines, "sort @timestamp asc"]
    lines.append(f"limit {rows}")
    return "\n| ".join(lines)


def _second(row: Mapping[str, str]) -> int:
    """The whole epoch second of a Logs Insights row's `@timestamp` (UTC)."""
    moment = datetime.strptime(row["@timestamp"], "%Y-%m-%d %H:%M:%S.%f")
    return floor(moment.replace(tzinfo=UTC).timestamp())


def _row_key(row: Mapping[str, str]) -> tuple[str | None, ...]:
    """A stable identity of a Logs Insights row: its pointer, else its time and request id."""
    if "@ptr" in row:
        return (row["@ptr"],)
    return (row.get("@timestamp"), row.get("request_id"))


class LogsInsightsEvents:
    """EventStore over the wide-event log lines of one log group, queried with Logs Insights.

    Time bounds go to Logs Insights in whole seconds (start rounded down, end up), so a
    window may include events of the second around its edges. Logs Insights returns at most
    10,000 rows per query, so a larger limit of raw events is served by paging forward;
    counts by group stay capped at 10,000 groups. Each query waits at most 15 s for its
    results before it is stopped and TimeoutError raised.
    """

    def __init__(self, logs: Any, log_group: str, clock: Clock, sleep: Sleep) -> None:
        """Query log_group with the logs client, timing the wait with clock and sleep."""
        self._logs = logs
        self._log_group = log_group
        self._clock = clock
        self._sleep = sleep

    def query(
        self,
        *,
        start: float,
        end: float,
        filters: Mapping[str, str] | None = None,
        group_by: Sequence[str] = (),
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return events in [start, end) oldest first, or per-group counts largest first."""
        groups = [_field(name) for name in group_by]
        try:
            conditions = [condition(name, value) for name, value in (filters or {}).items()]
        except NothingMatches:
            return []
        if limit <= 0 or end <= start:
            return []
        if groups:
            text = _text(conditions, groups, min(limit, MAX_QUERY_ROWS))
            found = self._run(text, floor(start), ceil(end))
            return [
                {**{g: _typed(g, r.get(g)) for g in groups}, "count": int(r[COUNT_ALIAS])}
                for r in found
            ]
        found = self._oldest(conditions, floor(start), ceil(end), limit)
        return [{name: _typed(name, r.get(name)) for name in DIMENSIONS} for r in found]

    def _oldest(
        self, conditions: list[str], start: int, end: int, limit: int
    ) -> list[dict[str, str]]:
        """The oldest limit events of [start, end] seconds, paging forward past the row cap.

        A limit within 10,000 rows is one query. Beyond it, each page queries from a cursor
        second to the end; a full page moves the cursor to the whole second of its last row
        and the next page skips the rows already taken in that second. Pages are bounded by
        twice the pages wanted plus two; past the bound, or when one second alone holds
        10,000 events, TruncatedQuery is raised instead of returning a short result.
        """
        if limit <= MAX_QUERY_ROWS:
            return self._run(_text(conditions, (), limit), start, end)
        pages = ceil(limit / MAX_QUERY_ROWS)
        budget = 2 * pages + 2
        text = _text(conditions, (), MAX_QUERY_ROWS)
        taken: list[dict[str, str]] = []
        boundary: set[tuple[str | None, ...]] = set()
        cursor = start
        for _ in range(budget):
            found = self._run(text, cursor, end)
            taken += [r for r in found if _row_key(r) not in boundary]
            if len(found) < MAX_QUERY_ROWS or len(taken) >= limit:
                return taken[:limit]
            last = _second(found[-1])
            if last <= cursor:
                stamp = datetime.fromtimestamp(cursor, UTC).isoformat()
                raise TruncatedQuery(
                    f"{MAX_QUERY_ROWS} or more events in the second starting {stamp}"
                )
            boundary = {_row_key(r) for r in found if _second(r) == last}
            cursor = last
        raise TruncatedQuery(f"more than {budget} pages needed for {limit} events")

    def _run(self, query: str, start: int, end: int) -> list[dict[str, str]]:
        """Run query over [start, end] seconds and return its rows as field-to-value maps."""
        query_id = self._logs.start_query(
            logGroupName=self._log_group, startTime=start, endTime=end, queryString=query
        )["queryId"]
        began = self._clock()
        while True:
            response = self._logs.get_query_results(queryId=query_id)
            status = response["status"]
            if status == "Complete":
                return [
                    {cell["field"]: cell["value"] for cell in r if "value" in cell}
                    for r in response["results"]
                ]
            if status not in PENDING:
                raise RuntimeError(f"Logs Insights query {query_id} ended {status}")
            if self._clock() - began >= QUERY_TIMEOUT_SECONDS:
                with suppress(ClientError):
                    self._logs.stop_query(queryId=query_id)
                raise TimeoutError(
                    f"Logs Insights query {query_id} took over {QUERY_TIMEOUT_SECONDS:g} s"
                )
            self._sleep(QUERY_POLL_SECONDS)


class SliMetrics:
    """MetricsSource over the SLI counters the service publishes per SLO in CloudWatch."""

    def __init__(self, cloudwatch: Any) -> None:
        """Read metrics with the cloudwatch client."""
        self._cloudwatch = cloudwatch

    def counts(self, spec: SloSpec, now: float) -> WindowCounts:
        """Return good and total events of spec for every window ending at now."""
        return WindowCounts(
            window=self.between(spec, now - spec.window_hours * 3600, now),
            h1=self.between(spec, now - 3600, now),
            m5=self.between(spec, now - 300, now),
            h6=self.between(spec, now - 6 * 3600, now),
            m30=self.between(spec, now - 1800, now),
        )

    def between(self, spec: SloSpec, start: float, end: float) -> Counts:
        """Return good and total events of spec in [start, end); an empty range has none.

        CloudWatch aligns the range to whole minutes, its finest resolution here.
        """
        if end <= start:
            return Counts(good=0, total=0)
        period = max(60, ceil((end - start) / 60) * 60)
        queries = [
            {
                "Id": key,
                "MetricStat": {
                    "Metric": {
                        "Namespace": NAMESPACE,
                        "MetricName": name,
                        "Dimensions": [{"Name": DIMENSION, "Value": spec.name}],
                    },
                    "Period": period,
                    "Stat": "Sum",
                },
                "ReturnData": True,
            }
            for key, name in (("good", GOOD_METRIC), ("total", TOTAL_METRIC))
        ]
        sums = {"good": 0.0, "total": 0.0}
        request: dict[str, Any] = {
            "MetricDataQueries": queries,
            "StartTime": datetime.fromtimestamp(start, UTC),
            "EndTime": datetime.fromtimestamp(end, UTC),
        }
        while True:
            response = self._cloudwatch.get_metric_data(**request)
            for result in response["MetricDataResults"]:
                sums[result["Id"]] += sum(result.get("Values", ()))
            if not response.get("NextToken"):
                break
            request["NextToken"] = response["NextToken"]
        return Counts(good=round(sums["good"]), total=round(sums["total"]))


class MetricsVerifier:
    """Verifier that waits in-process for a post-action window, then reads its SLI counts.

    It checks every 30 s until the window has elapsed plus 60 s for metric ingestion, or 6
    minutes have passed since the call, whichever comes first, and returns the counts of the
    window up to then: a cut-short window gives the partial counts seen so far. The window
    starts at the first whole minute from `since`, the finest resolution of the metrics, so
    no minute from before the action is counted.
    """

    def __init__(self, metrics: SliMetrics, clock: Clock, sleep: Sleep) -> None:
        """Read counts through metrics, waiting with clock and sleep."""
        self._metrics = metrics
        self._clock = clock
        self._sleep = sleep

    def verify(self, spec: SloSpec, since: float, minutes: int = 5) -> Counts:
        """Return good and total requests of spec in [since, since + minutes)."""
        end = since + minutes * 60
        ready = end + INGESTION_SECONDS
        deadline = self._clock() + VERIFY_MAX_WAIT_SECONDS
        while (now := self._clock()) < min(ready, deadline):
            self._sleep(min(VERIFY_POLL_SECONDS, min(ready, deadline) - now))
        start = ceil(since / 60) * 60
        return self._metrics.between(spec, start, min(end, self._clock()))


def _build_of(description: str) -> str:
    """The build id in a version description `build <id>`, or "unknown"."""
    found = fullmatch(r"build (\S+)", description.strip())
    return found.group(1) if found else UNKNOWN_BUILD


def _epoch(modified: str) -> float:
    """Seconds since the epoch of a Lambda LastModified timestamp."""
    return datetime.strptime(modified, "%Y-%m-%dT%H:%M:%S.%f%z").timestamp()


class ServiceDocument:
    """The service's JSON document in one SSM String parameter, read and merged whole.

    A missing or malformed document reads as empty, as the service reads it. A write merges
    changes into the current document and rewrites it; SSM offers no conditional write, so
    concurrent writers may lose one another's change, and the responder is expected to be
    the only writer.
    """

    def __init__(self, ssm: Any, parameter: str) -> None:
        """Keep the document in the SSM parameter named parameter."""
        self._ssm = ssm
        self._parameter = parameter

    def read(self) -> dict[str, Any]:
        """The current document, empty when it is missing or not a JSON object."""
        try:
            raw = self._ssm.get_parameter(Name=self._parameter)["Parameter"]["Value"]
        except ClientError as error:
            if _code(error) == "ParameterNotFound":
                return {}
            raise
        try:
            document = loads(raw)
        except JSONDecodeError:
            return {}
        return document if isinstance(document, dict) else {}

    def write(self, changes: Mapping[str, Any]) -> None:
        """Merge changes into the document, keeping every other key."""
        self._ssm.put_parameter(
            Name=self._parameter,
            Value=dumps(self.read() | dict(changes), sort_keys=True),
            Type="String",
            Overwrite=True,
        )


def _code(error: ClientError) -> str | None:
    """The AWS error code of a client error."""
    return error.response.get("Error", {}).get("Code")


class LambdaDeploys:
    """DeployLog over the published versions of one function and the alias serving traffic.

    A deploy is a published version, effective from its publish time. A rollback points the
    alias, with all its traffic, at an earlier version and stamps the alias description
    `rollback <build> at <epoch>`, so the version it serves counts as redeployed at that
    time: while the alias serves that build on a version that is not the newest, it is
    current with that stamp and heads the history, as the simulation appends a restored
    deploy. An alias moved by hand to an older version leads the history at its publish time
    without appearing twice.

    Rollback follows the simulation's rule: the build rolled back from is recorded durably in
    the service document under `abandoned_builds`, and the target is the newest version older
    than the serving one whose build is neither serving nor abandoned. So repeated rollbacks
    walk further back, never return to an abandoned build even after newer publishes, and
    never go beyond the oldest version: with nothing eligible the current deploy stays and is
    returned, and nothing is written. Each write keeps only abandoned builds that some
    published version still carries, and at most MAX_ABANDONED_BUILDS of the latest, so the
    document stays far under the SSM standard tier's 4 KB.
    """

    def __init__(
        self,
        lambda_: Any,
        function_name: str,
        alias: str,
        services: frozenset[str],
        clock: Clock,
        document: ServiceDocument,
    ) -> None:
        """Track function_name and its alias for services; document keeps abandoned builds."""
        self._lambda = lambda_
        self._function = function_name
        self._alias = alias
        self._services = services
        self._clock = clock
        self._document = document

    def _versions(self, service: str) -> list[Deploy]:
        """Every published version of the function as a deploy, oldest first."""
        pages = self._lambda.get_paginator("list_versions_by_function").paginate(
            FunctionName=self._function
        )
        deploys = [
            Deploy(
                service=service,
                version=v["Version"],
                build_id=_build_of(v.get("Description", "")),
                at=_epoch(v["LastModified"]),
            )
            for page in pages
            for v in page["Versions"]
            if v["Version"].isdigit()
        ]
        return sorted(deploys, key=lambda d: int(d.version))

    def _serving(self, service: str) -> tuple[Deploy, list[Deploy], bool]:
        """The deploy the alias serves, every version, and whether a rollback restored it."""
        _known(self._services, service)
        alias = self._lambda.get_alias(FunctionName=self._function, Name=self._alias)
        versions = self._versions(service)
        for deploy in versions:
            if deploy.version != alias["FunctionVersion"]:
                continue
            stamp = _rollback_stamp(alias.get("Description", ""))
            if stamp is None or stamp[0] != deploy.build_id or deploy is versions[-1]:
                return deploy, versions, False
            return deploy.model_copy(update={"at": stamp[1]}), versions, True
        raise LookupError(f"alias {self._alias} serves unpublished {alias['FunctionVersion']}")

    def history(self, service: str, limit: int = 10) -> list[Deploy]:
        """Return the latest deploys of service, newest first, the serving one leading."""
        if service not in self._services:
            return []
        try:
            serving, versions, restored = self._serving(service)
        except LookupError:
            return self._versions(service)[::-1][: max(0, limit)]
        except ClientError as error:
            if _code(error) != "ResourceNotFoundException":
                raise
            return self._versions(service)[::-1][: max(0, limit)]
        latest = versions[::-1]
        if serving.version != versions[-1].version:
            if not restored:
                latest = [d for d in latest if d.version != serving.version]
            latest.insert(0, serving)
        return latest[: max(0, limit)]

    def current(self, service: str) -> Deploy:
        """Return the version the alias serves."""
        return self._serving(service)[0]

    def rollback(self, service: str) -> Deploy:
        """Point the alias at the newest older version of a build not abandoned; return it."""
        serving, versions, _ = self._serving(service)
        recorded = self._document.read().get(ABANDONED_KEY)
        abandoned = (
            [b for b in recorded if isinstance(b, str)] if isinstance(recorded, list) else []
        )
        excluded = {*abandoned, serving.build_id}
        number = int(serving.version)
        earlier = [d for d in versions if int(d.version) < number and d.build_id not in excluded]
        if not earlier:
            return serving
        target = earlier[-1]
        if serving.build_id not in abandoned:
            published = {d.build_id for d in versions}
            kept = [b for b in abandoned if b in published]
            self._document.write({ABANDONED_KEY: [*kept, serving.build_id][-MAX_ABANDONED_BUILDS:]})
        now = self._clock()
        self._lambda.update_alias(
            FunctionName=self._function,
            Name=self._alias,
            FunctionVersion=target.version,
            Description=f"rollback {target.build_id} at {now}",
            RoutingConfig={"AdditionalVersionWeights": {}},
        )
        return target.model_copy(update={"at": now})


def _rollback_stamp(description: str) -> tuple[str, float] | None:
    """The build and epoch a rollback stamped on the alias description, or None."""
    found = fullmatch(r"rollback (\S+) at ([0-9]+(?:\.[0-9]+)?)", description.strip())
    return (found.group(1), float(found.group(2))) if found else None


class SsmFlags:
    """FlagStore over the flags in the service document.

    Keys the responder keeps for itself, such as `abandoned_builds`, are neither listed nor
    settable as flags.
    """

    def __init__(self, document: ServiceDocument, services: frozenset[str]) -> None:
        """Keep the flags of services in document."""
        self._document = document
        self._services = services

    def get(self, service: str) -> dict[str, Any]:
        """Return every flag of service in the document."""
        if service not in self._services:
            return {}
        return {k: v for k, v in self._document.read().items() if k not in RESERVED_KEYS}

    def set(self, service: str, flag: str, value: Any) -> None:
        """Change one flag of service, keeping the others; reserved keys raise ValueError."""
        _known(self._services, service)
        if flag in RESERVED_KEYS:
            raise ValueError(f"{flag} is reserved and cannot be set as a flag")
        self._document.write({flag: value})


class LambdaControls:
    """Controls over the function's reserved concurrency and the flags document.

    The concurrency cap is reserved on the function and recorded as `concurrency_cap` in the
    flags document, which the service reads to model the relief a low cap brings to DynamoDB
    throttling. The deploy freeze is the `deploy_freeze` flag.
    """

    def __init__(
        self, lambda_: Any, function_name: str, flags: SsmFlags, services: frozenset[str]
    ) -> None:
        """Reserve concurrency on function_name for services and record levers in flags."""
        self._lambda = lambda_
        self._function = function_name
        self._flags = flags
        self._services = services

    def set_concurrency(self, service: str, value: int) -> None:
        """Reserve value concurrent executions for the function and record the cap."""
        _known(self._services, service)
        self._lambda.put_function_concurrency(
            FunctionName=self._function, ReservedConcurrentExecutions=value
        )
        self._flags.set(service, CAP_FLAG, value)

    def freeze(self, service: str, on: bool) -> None:
        """Block or allow new deploys of service through the deploy_freeze flag."""
        self._flags.set(service, FREEZE_FLAG, on)


def aws_world(
    *,
    log_group: str,
    function_name: str,
    alias: str,
    flags_parameter: str,
    slos: SloFile,
    clock: Clock,
    logs: Any = None,
    cloudwatch: Any = None,
    lambda_: Any = None,
    ssm: Any = None,
    sleep: Sleep = sleep_seconds,
) -> World:
    """Bundle the AWS adapters of the deployed service owning slos as a World.

    Clients default to boto3 clients of the ambient region and credentials; clock and sleep
    time the bounded waits of queries and verification.
    """
    services = _services(slos)
    metrics = SliMetrics(cloudwatch or client("cloudwatch"))
    lambda_client = lambda_ or client("lambda")
    document = ServiceDocument(ssm or client("ssm"), flags_parameter)
    flags = SsmFlags(document, services)
    return World(
        events=LogsInsightsEvents(logs or client("logs"), log_group, clock, sleep),
        metrics=metrics,
        deploys=LambdaDeploys(lambda_client, function_name, alias, services, clock, document),
        flags=flags,
        controls=LambdaControls(lambda_client, function_name, flags, services),
        verifier=MetricsVerifier(metrics, clock, sleep),
    )
