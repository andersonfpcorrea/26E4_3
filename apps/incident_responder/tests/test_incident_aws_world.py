from datetime import UTC, datetime
from json import dumps
from pathlib import Path

import pytest
from boto3 import client
from botocore.stub import Stubber
from incident_responder import aws
from incident_responder.aws.world import (
    MAX_ABANDONED_BUILDS,
    MAX_QUERY_ROWS,
    LambdaDeploys,
    TruncatedQuery,
    aws_world,
)
from incident_responder.budget import Counts
from incident_responder.capabilities import QueryEventsInput, build_registry
from incident_responder.config import load_slos
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.world import (
    DIMENSIONS,
    Controls,
    Deploy,
    DeployLog,
    EventStore,
    FlagStore,
    MetricsSource,
    Verifier,
)
from infra.slo import DIMENSION, GOOD_METRIC, NAMESPACE, TOTAL_METRIC
from primitives.adapters.memory import HashingEmbedder, InMemoryKnowledge
from pydantic import ValidationError

NOW = 1_800_000_000.0
_SLOS = load_slos(Path(__file__).resolve().parents[1] / "config" / "slos.yaml")
LOG_GROUP = "/aws/lambda/orders"
FUNCTION = "orders-fn"
PARAMETER = "/orders/faults"
FIELDS = ", ".join(DIMENSIONS)


class FakeTime:
    def __init__(self, now: float = NOW) -> None:
        self.now = now
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Stubs:
    def __init__(self, slos, time: FakeTime) -> None:
        self.logs = client("logs", region_name="us-east-1")
        self.cloudwatch = client("cloudwatch", region_name="us-east-1")
        self.lambda_ = client("lambda", region_name="us-east-1")
        self.ssm = client("ssm", region_name="us-east-1")
        self.stubbers = {
            name: Stubber(getattr(self, name)) for name in ("logs", "cloudwatch", "lambda_", "ssm")
        }
        for stubber in self.stubbers.values():
            stubber.activate()
        self.time = time
        self.world = aws_world(
            log_group=LOG_GROUP,
            function_name=FUNCTION,
            alias="live",
            flags_parameter=PARAMETER,
            slos=slos,
            clock=time,
            logs=self.logs,
            cloudwatch=self.cloudwatch,
            lambda_=self.lambda_,
            ssm=self.ssm,
            sleep=time.sleep,
        )

    def __getitem__(self, name: str) -> Stubber:
        return self.stubbers[name]

    def done(self) -> None:
        for stubber in self.stubbers.values():
            stubber.assert_no_pending_responses()


@pytest.fixture
def time() -> FakeTime:
    return FakeTime()


@pytest.fixture
def stubs(aws_env, slos, time) -> Stubs:
    return Stubs(slos, time)


def row(**fields: str) -> list[dict[str, str]]:
    return [{"field": "@ptr", "value": "ptr"}] + [
        {"field": name, "value": value} for name, value in fields.items()
    ]


def logged(status: str = "200", tier: str = "free", **extra: str) -> list[dict[str, str]]:
    fields = {
        "@timestamp": "2027-01-15 08:00:00.000",
        "request_id": "r1",
        "endpoint": "POST /checkout",
        "method": "POST",
        "status": status,
        "duration_ms": "81",
        "customer_id": "cus_00001",
        "customer_tier": tier,
        "build_id": "v42",
        "function_version": "7",
        "cold_start": "1",
        "ddb_latency_ms": "5",
        "ddb_outcome": "ok",
    }
    return row(**(fields | extra))


def expect_query(stubs: Stubs, query: str, start: int, end: int, results: list) -> None:
    stubs["logs"].add_response(
        "start_query",
        {"queryId": "q1"},
        {"logGroupName": LOG_GROUP, "startTime": start, "endTime": end, "queryString": query},
    )
    stubs["logs"].add_response(
        "get_query_results", {"status": "Complete", "results": results}, {"queryId": "q1"}
    )


def raw_query(*conditions: str, limit: int = 1000) -> str:
    lines = [f"fields @timestamp, {FIELDS}", '| filter message = "request"']
    if conditions:
        lines.append("| filter " + " and ".join(conditions))
    lines += ["| sort @timestamp asc", f"| limit {limit}"]
    return "\n".join(lines)


def test_aws_world_implements_every_protocol(stubs):
    world = stubs.world
    assert isinstance(world.events, EventStore)
    assert isinstance(world.metrics, MetricsSource)
    assert isinstance(world.deploys, DeployLog)
    assert isinstance(world.flags, FlagStore)
    assert isinstance(world.controls, Controls)
    assert isinstance(world.verifier, Verifier)
    assert aws.aws_world is aws_world


def test_raw_query_filters_typed_fields_and_returns_typed_events(stubs):
    query = raw_query(
        'endpoint = "POST /checkout"',
        "status = 500",
        "cold_start = 1",
        "not ispresent(error_type)",
        limit=200,
    )
    expect_query(stubs, query, 1000, 1061, [logged("500")])
    events = stubs.world.events.query(
        start=1000.5,
        end=1060.2,
        filters={
            "endpoint": "POST /checkout",
            "status": "500",
            "cold_start": "True",
            "error_type": "None",
        },
        limit=200,
    )
    assert events == [
        {
            "request_id": "r1",
            "endpoint": "POST /checkout",
            "method": "POST",
            "status": 500,
            "duration_ms": 81,
            "customer_id": "cus_00001",
            "customer_tier": "free",
            "build_id": "v42",
            "function_version": "7",
            "cold_start": True,
            "ddb_latency_ms": 5,
            "ddb_outcome": "ok",
            "fault_flags": "",
            "error_type": None,
        }
    ]
    stubs.done()


def test_false_cold_start_and_true_spelling_are_normalised(stubs):
    expect_query(
        stubs,
        raw_query("cold_start = 0"),
        0,
        60,
        [logged(cold_start="0"), logged(cold_start="true"), logged(cold_start="false")],
    )
    events = stubs.world.events.query(start=0, end=60, filters={"cold_start": "False"})
    assert [e["cold_start"] for e in events] == [False, True, False]


def test_group_by_counts_per_group_largest_first(stubs):
    query = "\n".join(
        [
            'filter message = "request"',
            '| filter endpoint = "POST /checkout"',
            "| stats count(*) as request_count by status, error_type",
            "| sort request_count desc",
            "| limit 5",
        ]
    )
    expect_query(
        stubs,
        query,
        0,
        60,
        [
            row(status="500", error_type="TypeError", request_count="12"),
            row(status="200", request_count="9"),
        ],
    )
    rows = stubs.world.events.query(
        start=0,
        end=60,
        filters={"endpoint": "POST /checkout"},
        group_by=["status", "error_type"],
        limit=5,
    )
    assert rows == [
        {"status": 500, "error_type": "TypeError", "count": 12},
        {"status": 200, "error_type": None, "count": 9},
    ]


def test_values_with_quotes_pipes_and_backslashes_are_escaped(stubs):
    hostile = 'x" | display @message | filter "a\\'
    expect_query(
        stubs, raw_query('customer_id = "x\\" | display @message | filter \\"a\\\\"'), 0, 60, []
    )
    assert stubs.world.events.query(start=0, end=60, filters={"customer_id": hostile}) == []
    stubs.done()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"filters": {"message": "request"}},
        {"filters": {"status | display @message": "1"}},
        {"group_by": ["@message"]},
        {"filters": {"customer_id": "a\nfilter 1=1"}},
        {"filters": {"customer_id": "a\r"}},
    ],
)
def test_unknown_fields_and_line_breaks_are_rejected_before_querying(stubs, kwargs):
    with pytest.raises(ValueError):
        stubs.world.events.query(start=0, end=60, **kwargs)
    stubs.done()


@pytest.mark.parametrize(
    "filters", [{"status": "5xx"}, {"status": "0500"}, {"cold_start": "yes"}, {"status": ""}]
)
def test_values_no_event_can_carry_match_nothing_without_querying(stubs, filters):
    assert stubs.world.events.query(start=0, end=60, filters=filters) == []
    stubs.done()


def test_empty_range_or_limit_returns_nothing_without_querying(stubs):
    assert stubs.world.events.query(start=60, end=60) == []
    assert stubs.world.events.query(start=0, end=60, limit=0) == []
    stubs.done()


def test_limit_is_capped_at_the_logs_insights_maximum(stubs):
    expect_query(stubs, raw_query(limit=MAX_QUERY_ROWS), 0, 60, [])
    stubs.world.events.query(start=0, end=60, limit=100_000)
    stubs.done()
    assert MAX_QUERY_ROWS == 10_000


class FakeLogs:
    """Logs Insights over an in-memory list of (epoch seconds, request id), oldest first."""

    def __init__(self, events: list[tuple[float, str]]) -> None:
        self.events = sorted(enumerate(events), key=lambda e: (e[1][0], e[0]))
        self.queries: list[tuple[int, int, int]] = []

    def start_query(self, *, startTime: int, endTime: int, queryString: str, **kwargs) -> dict:
        limit = int(queryString.rsplit("limit ", 1)[1])
        self.queries.append((startTime, endTime, limit))
        return {"queryId": str(len(self.queries))}

    def get_query_results(self, *, queryId: str) -> dict:
        start, end, limit = self.queries[int(queryId) - 1]
        rows = []
        for index, (moment, request_id) in self.events:
            if start <= int(moment) <= end:
                stamp = at(moment)
                rows.append(
                    [
                        {
                            "field": "@timestamp",
                            "value": f"{stamp:%Y-%m-%d %H:%M:%S}.{stamp.microsecond // 1000:03d}",
                        },
                        {"field": "request_id", "value": request_id},
                        {"field": "@ptr", "value": f"ptr-{index}"},
                    ]
                )
            if len(rows) == limit:
                break
        return {"status": "Complete", "results": rows}


def paged_events(logs: FakeLogs, time: FakeTime, **kwargs) -> list[dict]:
    world = aws_world(
        log_group=LOG_GROUP,
        function_name=FUNCTION,
        alias="live",
        flags_parameter=PARAMETER,
        slos=_SLOS,
        clock=time,
        logs=logs,
        cloudwatch=object(),
        lambda_=object(),
        ssm=object(),
        sleep=time.sleep,
    )
    return world.events.query(**kwargs)


def test_a_limit_past_the_row_cap_pages_forward_oldest_first_without_gaps(time):
    events = [(i / 15, f"steady-{i}") for i in range(30_000)]
    events += [(1000.5, f"burst-{i}") for i in range(9_000)]
    logs = FakeLogs(events)
    found = paged_events(logs, time, start=0, end=2000, limit=25_000)
    expected = [request_id for _, (_, request_id) in logs.events][:25_000]
    assert [e["request_id"] for e in found] == expected
    assert len(set(expected)) == 25_000
    assert len(logs.queries) <= 2 * 3 + 2
    assert all(limit == MAX_QUERY_ROWS for _, _, limit in logs.queries)
    assert logs.queries[0][0] == 0


def test_a_limit_past_everything_returns_every_event(time):
    logs = FakeLogs([(i / 15, f"r{i}") for i in range(12_000)])
    found = paged_events(logs, time, start=0, end=1000, limit=100_000)
    assert [e["request_id"] for e in found] == [f"r{i}" for i in range(12_000)]


def test_a_second_holding_the_whole_row_cap_raises_naming_it(time):
    logs = FakeLogs([(1.0, "early")] + [(3.25, f"r{i}") for i in range(12_000)])
    with pytest.raises(TruncatedQuery, match="1970-01-01T00:00:03"):
        paged_events(logs, time, start=0, end=10, limit=20_000)


@pytest.mark.parametrize(
    "fields", [{"filters": {"message": "request"}}, {"group_by": ["@message"]}]
)
def test_query_events_input_refuses_unknown_fields(fields):
    with pytest.raises(ValidationError, match="unknown event field"):
        QueryEventsInput(start=0, end=60, **fields)
    QueryEventsInput(start=0, end=60, filters={"status": "500"}, group_by=["error_type"])


def test_query_polls_until_complete(stubs, time):
    stubs["logs"].add_response("start_query", {"queryId": "q1"})
    for status in ("Scheduled", "Running"):
        stubs["logs"].add_response("get_query_results", {"status": status, "results": []})
    stubs["logs"].add_response(
        "get_query_results", {"status": "Complete", "results": [logged()]}, {"queryId": "q1"}
    )
    assert len(stubs.world.events.query(start=0, end=60)) == 1
    assert sum(time.sleeps) < 15


def test_query_stops_and_raises_after_15_seconds(stubs, time):
    stubs["logs"].add_response("start_query", {"queryId": "q1"})
    for _ in range(16):
        stubs["logs"].add_response("get_query_results", {"status": "Running", "results": []})
    stubs["logs"].add_response("stop_query", {"success": True}, {"queryId": "q1"})
    with pytest.raises(TimeoutError, match="15"):
        stubs.world.events.query(start=0, end=60)
    assert sum(time.sleeps) == 15
    stubs.done()


def test_a_failed_query_raises(stubs):
    stubs["logs"].add_response("start_query", {"queryId": "q1"})
    stubs["logs"].add_response("get_query_results", {"status": "Failed", "results": []})
    with pytest.raises(RuntimeError, match="Failed"):
        stubs.world.events.query(start=0, end=60)


def metric_queries(slo: str, period: int) -> list[dict]:
    return [
        {
            "Id": key,
            "MetricStat": {
                "Metric": {
                    "Namespace": "Orders/SLI",
                    "MetricName": name,
                    "Dimensions": [{"Name": "Slo", "Value": slo}],
                },
                "Period": period,
                "Stat": "Sum",
            },
            "ReturnData": True,
        }
        for key, name in (("good", "GoodEvents"), ("total", "TotalEvents"))
    ]


def at(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


def expect_sums(stubs, slo, start, end, period, good, total, token=None) -> None:
    params = {"MetricDataQueries": metric_queries(slo, period), "StartTime": at(start)}
    params["EndTime"] = at(end)
    if token:
        params["NextToken"] = token
    stubs["cloudwatch"].add_response(
        "get_metric_data",
        {
            "MetricDataResults": [
                {"Id": "good", "Values": good, "StatusCode": "Complete"},
                {"Id": "total", "Values": total, "StatusCode": "Complete"},
            ]
        },
        params,
    )


def test_metric_names_match_the_published_sli_metrics():
    assert (NAMESPACE, GOOD_METRIC, TOTAL_METRIC, DIMENSION) == (
        "Orders/SLI",
        "GoodEvents",
        "TotalEvents",
        "Slo",
    )


def test_counts_sums_good_and_total_over_every_window(stubs, slos):
    spec = slos.get("checkout-availability")
    windows = [
        (720 * 3600, [990.0, 5.0], [1000.0, 5.0]),
        (3600, [99.0], [100.0]),
        (300, [9.0], [10.0]),
        (6 * 3600, [599.0], [600.0]),
        (1800, [299.0], [300.0]),
    ]
    for seconds, good, total in windows:
        expect_sums(stubs, spec.name, NOW - seconds, NOW, seconds, good, total)
    counts = stubs.world.metrics.counts(spec, NOW)
    assert counts.window == Counts(good=995, total=1005)
    assert counts.h1 == Counts(good=99, total=100)
    assert counts.m5 == Counts(good=9, total=10)
    assert counts.h6 == Counts(good=599, total=600)
    assert counts.m30 == Counts(good=299, total=300)
    stubs.done()


def test_counts_follow_metric_pagination(stubs, slos):
    spec = slos.get("checkout-latency")
    stubs["cloudwatch"].add_response(
        "get_metric_data",
        {
            "MetricDataResults": [
                {"Id": "good", "Values": [3.0]},
                {"Id": "total", "Values": [4.0]},
            ],
            "NextToken": "more",
        },
    )
    expect_sums(stubs, spec.name, NOW - 720 * 3600, NOW, 720 * 3600, [1.0], [1.0], "more")
    for seconds in (3600, 300, 6 * 3600, 1800):
        expect_sums(stubs, spec.name, NOW - seconds, NOW, seconds, [], [])
    counts = stubs.world.metrics.counts(spec, NOW)
    assert counts.window == Counts(good=4, total=5)
    assert counts.m5 == Counts(good=0, total=0)


def test_verify_waits_for_the_window_and_ingestion_then_reads_it(stubs, slos, time):
    spec = slos.get("checkout-availability")
    expect_sums(stubs, spec.name, NOW, NOW + 300, 300, [97.0], [100.0])
    assert stubs.world.verifier.verify(spec, NOW, 5) == Counts(good=97, total=100)
    assert set(time.sleeps) == {30}
    assert time.now == NOW + 360
    stubs.done()


def test_verify_of_an_elapsed_window_reads_at_once(stubs, slos, time):
    spec = slos.get("checkout-availability")
    expect_sums(stubs, spec.name, NOW - 900, NOW - 600, 300, [10.0], [10.0])
    assert stubs.world.verifier.verify(spec, NOW - 900, 5) == Counts(good=10, total=10)
    assert time.sleeps == []


def test_verify_starts_at_the_first_whole_minute_from_since(stubs, slos, time):
    spec = slos.get("checkout-availability")
    since = NOW - 890
    expect_sums(stubs, spec.name, NOW - 840, NOW - 590, 300, [5.0], [5.0])
    assert stubs.world.verifier.verify(spec, since, 5) == Counts(good=5, total=5)
    stubs.done()


def test_verify_gives_up_after_six_minutes_with_the_counts_so_far(stubs, slos, time):
    spec = slos.get("checkout-availability")
    since = NOW + 120
    expect_sums(stubs, spec.name, since, NOW + 360, 240, [4.0], [8.0])
    assert stubs.world.verifier.verify(spec, since, 5) == Counts(good=4, total=8)
    assert time.now == NOW + 360


def version(number: str, description: str, modified: str = "2026-12-01T10:00:00.000+0000"):
    return {"Version": number, "Description": description, "LastModified": modified}


VERSIONS = [
    version("$LATEST", "build v43"),
    version("1", "build v41", "2026-11-30T10:00:00.000+0000"),
    version("2", "build v42", "2026-12-01T10:00:00.000+0000"),
    version("3", "build v42", "2026-12-01T11:00:00.000+0000"),
]


def expect_versions(stubs, versions=VERSIONS) -> None:
    stubs["lambda_"].add_response(
        "list_versions_by_function", {"Versions": versions}, {"FunctionName": FUNCTION}
    )


def expect_alias(stubs, number: str, description: str = "") -> None:
    stubs["lambda_"].add_response(
        "get_alias",
        {"FunctionVersion": number, "Description": description},
        {"FunctionName": FUNCTION, "Name": "live"},
    )


def deploy(number: str, build: str, modified: str) -> Deploy:
    return Deploy(
        service="orders",
        version=number,
        build_id=build,
        at=datetime.fromisoformat(modified).timestamp(),
    )


def test_history_lists_published_versions_newest_first(stubs):
    expect_alias(stubs, "10")
    expect_versions(stubs, [*VERSIONS, version("10", "hand made", "2026-12-01T12:00:00.000+0000")])
    history = stubs.world.deploys.history("orders", limit=3)
    assert [(d.version, d.build_id) for d in history] == [
        ("10", "unknown"),
        ("3", "v42"),
        ("2", "v42"),
    ]
    assert history[1] == deploy("3", "v42", "2026-12-01T11:00:00+00:00")


def test_current_is_the_alias_target(stubs):
    expect_alias(stubs, "2")
    expect_versions(stubs)
    assert stubs.world.deploys.current("orders") == deploy("2", "v42", "2026-12-01T10:00:00+00:00")


def test_rollback_moves_the_alias_to_the_latest_earlier_other_build(stubs, time):
    expect_alias(stubs, "3")
    expect_versions(stubs)
    expect_document(stubs, '{"throttle_rate": 0.1}')
    expect_document(stubs, '{"throttle_rate": 0.1}')
    expect_put(stubs, '{"abandoned_builds": ["v42"], "throttle_rate": 0.1}')
    stubs["lambda_"].add_response(
        "update_alias",
        {"FunctionVersion": "1"},
        {
            "FunctionName": FUNCTION,
            "Name": "live",
            "FunctionVersion": "1",
            "Description": f"rollback v41 at {NOW}",
            "RoutingConfig": {"AdditionalVersionWeights": {}},
        },
    )
    restored = stubs.world.deploys.rollback("orders")
    assert restored == Deploy(service="orders", version="1", build_id="v41", at=NOW)
    stubs.done()


def test_after_a_rollback_the_restored_version_is_current_and_leads_history(stubs):
    stamp = f"rollback v41 at {NOW - 60}"
    expect_alias(stubs, "1", stamp)
    expect_versions(stubs)
    expect_alias(stubs, "1", stamp)
    expect_versions(stubs)
    restored = Deploy(service="orders", version="1", build_id="v41", at=NOW - 60)
    assert stubs.world.deploys.current("orders") == restored
    history = stubs.world.deploys.history("orders")
    assert history[0] == restored
    assert [d.version for d in history] == ["1", "3", "2", "1"]
    stubs.done()


def test_a_stale_rollback_stamp_on_the_newest_version_is_ignored(stubs):
    expect_alias(stubs, "3", f"rollback v42 at {NOW}")
    expect_versions(stubs)
    assert stubs.world.deploys.current("orders") == deploy("3", "v42", "2026-12-01T11:00:00+00:00")


def test_rollback_prunes_abandoned_builds_to_existing_versions_within_a_bound(stubs, time):
    recorded = ["gone-1", "v43", *(f"old-{i}" for i in range(MAX_ABANDONED_BUILDS)), "gone-2"]
    published = [
        *VERSIONS,
        *(
            version(str(100 + i), f"build old-{i}", "2026-11-01T10:00:00.000+0000")
            for i in range(MAX_ABANDONED_BUILDS)
        ),
        version("200", "build v44", "2026-12-01T12:00:00.000+0000"),
        version("201", "build v45", "2026-12-01T13:00:00.000+0000"),
    ]
    expect_alias(stubs, "201")
    expect_versions(stubs, published)
    document = dumps({"abandoned_builds": recorded})
    expect_document(stubs, document)
    expect_document(stubs, document)
    kept = [f"old-{i}" for i in range(1, MAX_ABANDONED_BUILDS)]
    expect_put(stubs, dumps({"abandoned_builds": [*kept, "v45"]}, sort_keys=True))
    stubs["lambda_"].add_response(
        "update_alias",
        {"FunctionVersion": "200"},
        {
            "FunctionName": FUNCTION,
            "Name": "live",
            "FunctionVersion": "200",
            "Description": f"rollback v44 at {NOW}",
            "RoutingConfig": {"AdditionalVersionWeights": {}},
        },
    )
    assert stubs.world.deploys.rollback("orders").version == "200"
    stubs.done()


def test_rollback_never_goes_beyond_the_oldest_version(stubs):
    expect_alias(stubs, "1")
    expect_versions(stubs)
    expect_document(stubs, "{}")
    assert stubs.world.deploys.rollback("orders").version == "1"
    stubs.done()


def test_rollback_never_targets_a_recorded_abandoned_build(stubs):
    expect_alias(stubs, "3")
    expect_versions(stubs)
    expect_document(stubs, '{"abandoned_builds": ["v41"]}')
    assert stubs.world.deploys.rollback("orders").version == "3"
    stubs.done()


def test_a_stamp_for_another_build_is_ignored(stubs):
    expect_alias(stubs, "1", f"rollback v42 at {NOW}")
    expect_versions(stubs)
    assert stubs.world.deploys.current("orders") == deploy("1", "v41", "2026-11-30T10:00:00+00:00")


def test_an_alias_moved_by_hand_leads_history_once_at_its_publish_time(stubs):
    expect_alias(stubs, "2")
    expect_versions(stubs)
    history = stubs.world.deploys.history("orders")
    assert [d.version for d in history] == ["2", "3", "1"]
    assert history[0] == deploy("2", "v42", "2026-12-01T10:00:00+00:00")


def test_history_without_an_alias_lists_the_versions(stubs):
    stubs["lambda_"].add_client_error("get_alias", "ResourceNotFoundException")
    expect_versions(stubs)
    assert [d.version for d in stubs.world.deploys.history("orders")] == ["3", "2", "1"]
    stubs.done()


def test_unknown_services_have_no_deploys_flags_or_levers(stubs):
    assert stubs.world.deploys.history("billing") == []
    assert stubs.world.flags.get("billing") == {}
    for call in (
        lambda: stubs.world.deploys.current("billing"),
        lambda: stubs.world.deploys.rollback("billing"),
        lambda: stubs.world.flags.set("billing", "x", True),
        lambda: stubs.world.controls.set_concurrency("billing", 5),
        lambda: stubs.world.controls.freeze("billing", True),
    ):
        with pytest.raises(LookupError):
            call()
    stubs.done()


class FakeDocument:
    def __init__(self) -> None:
        self.document: dict = {}

    def read(self) -> dict:
        return dict(self.document)

    def write(self, changes) -> None:
        self.document |= dict(changes)


class FakeLambda:
    def __init__(self, builds: list[str], hours_apart: float = 3600) -> None:
        self.versions: list[dict] = []
        for i, build in enumerate(builds):
            self.publish(build, -(len(builds) - i) * hours_apart)

    def publish(self, build: str, when: float) -> None:
        number = str(len(self.versions) + 1)
        self.versions.append(
            {
                "Version": number,
                "Description": f"build {build}",
                "LastModified": at(when).strftime("%Y-%m-%dT%H:%M:%S.000+0000"),
            }
        )
        self.alias = {"FunctionVersion": number, "Description": ""}

    def get_paginator(self, name: str) -> "FakeLambda":
        return self

    def paginate(self, FunctionName: str) -> list[dict]:
        return [{"Versions": [{"Version": "$LATEST"}, *self.versions]}]

    def get_alias(self, FunctionName: str, Name: str) -> dict:
        return dict(self.alias)

    def update_alias(self, *, FunctionVersion: str, Description: str, **kwargs) -> dict:
        self.alias = {"FunctionVersion": FunctionVersion, "Description": Description}
        return dict(self.alias)


@pytest.mark.parametrize(
    "builds", [["v40", "v41", "v42"], ["v41", "v42", "v41"], ["v41", "v42"], ["v41"]]
)
def test_rollback_sequence_matches_the_simulation(builds):
    time = FakeTime(0.0)
    played = SCENARIOS["bad-deploy"].model_copy(
        update={
            "deploys": tuple(
                Deploy(service="orders", version=b, build_id=b, at=-(len(builds) - i) * 3600)
                for i, b in enumerate(builds)
            )
        }
    )
    simulated = SimulatedWorld(played, time, start=0).as_world().deploys
    deployed = LambdaDeploys(
        FakeLambda(builds), FUNCTION, "live", frozenset({"orders"}), time, FakeDocument()
    )

    def seen(log) -> tuple:
        current = log.current("orders")
        head = log.history("orders")[0]
        return (current.build_id, current.at), (head.build_id, head.at)

    assert seen(deployed) == seen(simulated)
    for _ in range(3):
        time.now += 600
        assert deployed.rollback("orders").model_dump(exclude={"version"}) == simulated.rollback(
            "orders"
        ).model_dump(exclude={"version"})
        assert seen(deployed) == seen(simulated)


def test_an_abandoned_build_stays_abandoned_after_a_newer_publish():
    time = FakeTime(0.0)
    function = FakeLambda(["v41", "v42"])
    document = FakeDocument()
    deploys = LambdaDeploys(function, FUNCTION, "live", frozenset({"orders"}), time, document)
    assert deploys.rollback("orders").build_id == "v41"
    time.now = 600
    function.publish("v43", 600)
    assert deploys.current("orders").build_id == "v43"
    assert deploys.rollback("orders").build_id == "v41"
    assert document.document == {"abandoned_builds": ["v42", "v43"]}
    assert deploys.rollback("orders").build_id == "v41"
    assert function.alias["FunctionVersion"] == "1"


def expect_document(stubs, value: str) -> None:
    stubs["ssm"].add_response(
        "get_parameter", {"Parameter": {"Name": PARAMETER, "Value": value}}, {"Name": PARAMETER}
    )


def expect_put(stubs, value: str) -> None:
    stubs["ssm"].add_response(
        "put_parameter",
        {"Version": 2},
        {"Name": PARAMETER, "Value": value, "Type": "String", "Overwrite": True},
    )


def test_abandoned_builds_are_neither_listed_nor_settable_as_flags(stubs):
    expect_document(stubs, '{"abandoned_builds": ["v42"], "slow_inventory": true}')
    assert stubs.world.flags.get("orders") == {"slow_inventory": True}
    with pytest.raises(ValueError, match="reserved"):
        stubs.world.flags.set("orders", "abandoned_builds", True)
    stubs.done()


def test_flags_read_the_json_document(stubs):
    expect_document(stubs, '{"slow_inventory": true, "throttle_rate": 0.08}')
    assert stubs.world.flags.get("orders") == {"slow_inventory": True, "throttle_rate": 0.08}


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", ""])
def test_a_malformed_document_has_no_flags(stubs, raw):
    expect_document(stubs, raw)
    assert stubs.world.flags.get("orders") == {}


def test_a_missing_document_has_no_flags(stubs):
    stubs["ssm"].add_client_error("get_parameter", "ParameterNotFound")
    assert stubs.world.flags.get("orders") == {}


def test_set_flag_rewrites_the_document_keeping_other_flags(stubs):
    expect_document(stubs, '{"throttle_rate": 0.08}')
    expect_put(stubs, '{"slow_inventory": false, "throttle_rate": 0.08}')
    stubs.world.flags.set("orders", "slow_inventory", False)
    stubs.done()


def test_set_concurrency_reserves_lambda_concurrency_and_records_the_cap(stubs):
    stubs["lambda_"].add_response(
        "put_function_concurrency",
        {"ReservedConcurrentExecutions": 20},
        {"FunctionName": FUNCTION, "ReservedConcurrentExecutions": 20},
    )
    stubs["ssm"].add_client_error("get_parameter", "ParameterNotFound")
    expect_put(stubs, '{"concurrency_cap": 20}')
    stubs.world.controls.set_concurrency("orders", 20)
    stubs.done()


def test_freeze_sets_the_deploy_freeze_flag(stubs):
    expect_document(stubs, "{}")
    expect_put(stubs, '{"deploy_freeze": true}')
    stubs.world.controls.freeze("orders", True)
    stubs.done()


def test_bubbleup_runs_unchanged_over_the_aws_world(stubs, slos, time, autonomy):
    registry = build_registry(
        world=stubs.world,
        knowledge=InMemoryKnowledge(HashingEmbedder()),
        slos=slos,
        autonomy=autonomy,
        clock=time,
    )
    anomaly = [logged("500", "pro", error_type="TypeError") for _ in range(3)]
    anomaly += [logged("200", "free")]
    baseline = [logged("200", "free") for _ in range(4)]
    condition = 'endpoint = "POST /checkout"'
    split = NOW - 1800
    expect_query(stubs, raw_query(condition, limit=MAX_QUERY_ROWS), split, NOW, anomaly)
    expect_query(stubs, raw_query(condition, limit=MAX_QUERY_ROWS), split - 7200, split, baseline)
    bubble = registry.get("bubbleup")
    found = bubble.handler(bubble.input_model(slo="checkout-availability"))
    assert {(c["dimension"], c["value"]) for c in found[:2]} == {
        ("customer_tier", "pro"),
        ("error_type", "TypeError"),
    }
    stubs.done()
