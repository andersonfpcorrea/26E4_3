from collections import Counter
from pathlib import Path
from random import Random

import pytest
from incident_responder.config import SloSpec, load_slos
from incident_responder.scenarios import Traffic
from incident_responder.world import DIMENSIONS as WORLD_DIMENSIONS
from orders.core import (
    DIMENSIONS,
    Request,
    SliRule,
    StoreThrottled,
    handle,
    load_rules,
    sli,
)
from orders.flags import THROTTLE_FREE_BELOW, CachedFlags, Flags, parse_flags

REPO = Path(__file__).resolve().parents[3]
SLOS = load_slos(REPO / "apps" / "incident_responder" / "config" / "slos.yaml").slos
ORDERS_SRC = REPO / "services" / "orders" / "src"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class MemoryStore:
    def __init__(self) -> None:
        self.orders: dict[str, dict] = {}

    def put_order(self, order: dict) -> None:
        self.orders[order["order_id"]] = order

    def get_order(self, order_id: str) -> dict | None:
        return self.orders.get(order_id)


class ThrottlingStore(MemoryStore):
    def put_order(self, order: dict) -> None:
        raise StoreThrottled("ProvisionedThroughputExceededException")


class BrokenStore(MemoryStore):
    def put_order(self, order: dict) -> None:
        raise ConnectionError("endpoint unreachable")


def checkout(tier: str = "free", items: list | None = None) -> Request:
    return Request(
        method="POST",
        path="/checkout",
        customer_id="cus_00001",
        customer_tier=tier,
        body={"items": items if items is not None else [{"sku": "sku-1", "quantity": 1}]},
    )


def get(path: str) -> Request:
    return Request(method="GET", path=path, customer_id="cus_00001", customer_tier="free", body={})


def run(
    request: Request,
    *,
    flags: Flags | None = None,
    build_id: str = "v41",
    store: MemoryStore | None = None,
    rng: Random | None = None,
    clock: FakeClock | None = None,
    on_store_error=None,
) -> tuple[int, dict, dict]:
    clock = clock or FakeClock()
    return handle(
        request,
        store=store if store is not None else MemoryStore(),
        flags=flags or Flags(),
        build_id=build_id,
        function_version="17",
        rng=rng or Random(7),
        clock=clock,
        sleep=clock.sleep,
        on_store_error=on_store_error,
    )


def test_dimensions_are_the_single_source_of_the_responder():
    assert DIMENSIONS == WORLD_DIMENSIONS


@pytest.mark.parametrize(
    "request_",
    [checkout(), get("/orders/ord_missing"), get("/catalog"), get("/nowhere")],
)
def test_every_event_has_exactly_the_wide_event_dimensions(request_):
    _, _, event = run(request_)
    assert tuple(event) == WORLD_DIMENSIONS


def test_checkout_writes_an_order_that_can_be_read_back():
    store = MemoryStore()
    status, body, event = run(checkout(), store=store)
    assert status == 200
    assert event["endpoint"] == "POST /checkout"
    assert event["method"] == "POST"
    assert event["ddb_outcome"] == "ok"
    assert event["error_type"] is None
    order_id = body["order_id"]
    assert store.orders[order_id]["customer_id"] == "cus_00001"
    status, body, event = run(get(f"/orders/{order_id}"), store=store)
    assert status == 200
    assert body["order_id"] == order_id
    assert event["endpoint"] == "GET /orders/{id}"


def test_missing_order_is_404_and_unknown_route_is_404():
    status, _, event = run(get("/orders/ord_missing"))
    assert (status, event["error_type"]) == (404, "OrderNotFound")
    status, _, event = run(get("/nowhere"))
    assert (status, event["endpoint"], event["error_type"]) == (404, "unmatched", "RouteNotFound")


def test_catalog_is_static():
    status, body, event = run(get("/catalog"))
    assert status == 200
    assert body["items"]
    assert event["ddb_outcome"] == "ok"


def test_checkout_without_items_is_a_validation_error():
    status, _, event = run(checkout(items=[]))
    assert (status, event["error_type"]) == (400, "ValidationError")


def test_bad_build_fails_pro_checkouts_at_the_configured_rate():
    rng = Random(42)
    events = [run(checkout("pro"), build_id="v42", rng=rng)[2] for _ in range(1000)]
    failed = [e for e in events if e["status"] >= 500]
    assert abs(len(failed) / 1000 - 0.32) <= 0.05
    split = Counter((e["status"], e["error_type"]) for e in failed)
    assert set(split) == {(500, "TypeError"), (502, "Runtime.ExitError")}
    assert abs(split[(500, "TypeError")] / len(failed) - 0.6) <= 0.1
    assert all(e["build_id"] == "v42" and e["customer_tier"] == "pro" for e in failed)


def test_bad_build_rate_comes_from_the_flags():
    rng = Random(3)
    flags = Flags(bad_build_error_rate=1.0)
    assert all(
        run(checkout("pro"), build_id="v42", flags=flags, rng=rng)[0] >= 500 for _ in range(50)
    )


def test_bad_build_spares_other_tiers_and_endpoints():
    rng = Random(5)
    flags = Flags(bad_build_error_rate=1.0)
    for tier in ("free", "team"):
        assert run(checkout(tier), build_id="v42", flags=flags, rng=rng)[0] == 200
    assert run(get("/catalog"), build_id="v42", flags=flags, rng=rng)[0] == 200


def test_healthy_build_never_fails_with_5xx():
    rng = Random(11)
    store = MemoryStore()
    statuses = [
        run(checkout(tier), build_id="v41", rng=rng, store=store)[0]
        for tier in ("free", "team", "pro")
        for _ in range(400)
    ]
    assert max(statuses) < 500


def test_malformed_flags_are_served_with_defaults_and_no_fault_flags():
    for raw in ("{not json", None, "", "[1, 2]", '{"throttle_rate": 7}'):
        assert parse_flags(raw) == Flags()
    status, _, event = run(checkout(), flags=parse_flags("{not json"))
    assert status == 200
    assert event["fault_flags"] == ""


def test_well_formed_flags_are_parsed():
    flags = parse_flags('{"slow_inventory": true, "added_latency_ms": 25, "unknown": 1}')
    assert flags == Flags(slow_inventory=True, added_latency_ms=25)


def test_added_latency_shows_in_duration():
    _, _, event = run(checkout(), flags=Flags(added_latency_ms=120))
    assert event["duration_ms"] >= 120


def test_slow_inventory_adds_450_ms_to_a_fifth_of_checkouts_and_is_recorded():
    rng = Random(17)
    events = [run(checkout(), flags=Flags(slow_inventory=True), rng=rng)[2] for _ in range(1000)]
    slowed = [e for e in events if e["duration_ms"] >= 450]
    assert abs(len(slowed) / 1000 - 0.2) <= 0.05
    assert all(e["fault_flags"] == "slow_inventory" for e in events)
    assert all(e["status"] == 200 for e in events)
    _, _, catalog = run(get("/catalog"), flags=Flags(slow_inventory=True))
    assert catalog["fault_flags"] == ""


def test_throttle_gives_503_and_a_throttled_ddb_outcome():
    store = MemoryStore()
    status, _, event = run(checkout(), flags=Flags(throttle_rate=1.0), store=store)
    assert status == 503
    assert event["ddb_outcome"] == "throttled"
    assert event["error_type"] == "ProvisionedThroughputExceededException"
    assert event["ddb_latency_ms"] >= 400
    assert store.orders == {}


def test_throttle_threshold_mirrors_the_simulation():
    assert THROTTLE_FREE_BELOW == Traffic().throttle_free_below == 50


@pytest.mark.parametrize("cap", [None, 50, 100])
def test_throttle_continues_while_the_cap_is_unset_or_at_least_the_threshold(cap):
    status, _, event = run(checkout(), flags=Flags(throttle_rate=1.0, concurrency_cap=cap))
    assert (status, event["ddb_outcome"]) == (503, "throttled")


@pytest.mark.parametrize("cap", [0, 10, 49])
def test_a_concurrency_cap_below_the_threshold_stops_the_throttle(cap):
    store = MemoryStore()
    flags = Flags(throttle_rate=1.0, concurrency_cap=cap)
    status, _, event = run(checkout(), flags=flags, store=store)
    assert (status, event["ddb_outcome"]) == (200, "ok")
    assert len(store.orders) == 1


def test_a_cap_alone_never_throttles():
    status, _, _ = run(checkout(), flags=Flags(concurrency_cap=500))
    assert status == 200


def test_concurrency_cap_is_read_from_the_flags_document():
    flags = parse_flags('{"throttle_rate": 0.5, "concurrency_cap": 20, "deploy_freeze": true}')
    assert flags == Flags(throttle_rate=0.5, concurrency_cap=20)
    assert parse_flags('{"concurrency_cap": -1}') == Flags()


def test_a_throttling_store_gives_the_same_story_as_simulated_throttling():
    status, _, event = run(checkout(), store=ThrottlingStore())
    assert (status, event["ddb_outcome"]) == (503, "throttled")


def test_a_failing_store_is_a_recorded_server_error_not_a_crash():
    status, _, event = run(checkout(), store=BrokenStore())
    assert (status, event["ddb_outcome"], event["error_type"]) == (500, "error", "ConnectionError")


def test_latency_sli_uses_duration_never_status():
    latency = next(s for s in SLOS if s.kind == "latency")
    availability = next(s for s in SLOS if s.kind == "availability")
    slow_ok = {"endpoint": "POST /checkout", "status": 200, "duration_ms": 301}
    fast_error = {"endpoint": "POST /checkout", "status": 500, "duration_ms": 50}
    assert sli(slow_ok, SLOS) == {latency.name: (0, 1), availability.name: (1, 1)}
    assert sli(fast_error, SLOS) == {latency.name: (1, 1), availability.name: (0, 1)}


def test_sli_counts_only_slos_of_the_event_endpoint():
    _, _, event = run(get("/catalog"))
    assert sli(event, SLOS) == {}


def test_slowed_checkout_burns_latency_but_not_availability():
    rng = Random(1)
    flags = Flags(slow_inventory=True)
    events = [run(checkout(), flags=flags, rng=rng)[2] for _ in range(200)]
    slowed = next(e for e in events if e["duration_ms"] >= 450)
    assert sli(slowed, SLOS) == {"checkout-latency": (0, 1), "checkout-availability": (1, 1)}


EVENTS = [
    {"endpoint": "POST /checkout", "status": status, "duration_ms": duration}
    for status in (200, 400, 499, 500, 502, 503)
    for duration in (0, 299, 300, 301, 750)
]


@pytest.mark.parametrize("spec", SLOS, ids=lambda s: s.name)
def test_service_sli_rule_agrees_with_the_responder_rule(spec: SloSpec):
    rule = load_rules(f"[{spec.model_dump_json()}]")[0]
    assert (rule.name, rule.endpoint) == (spec.name, spec.endpoint)
    assert [rule.is_good(e) for e in EVENTS] == [spec.is_good(e) for e in EVENTS]


def test_sli_takes_service_rules_and_responder_specs_alike():
    rules = load_rules("[" + ",".join(s.model_dump_json() for s in SLOS) + "]")
    _, _, event = run(checkout(), flags=Flags(added_latency_ms=400))
    assert sli(event, rules) == sli(event, SLOS)


def test_rules_are_required():
    with pytest.raises(ValueError, match="SLO"):
        load_rules(None)
    with pytest.raises(ValueError, match="SLO"):
        load_rules("not json")


def test_service_rule_rejects_impossible_definitions():
    with pytest.raises(ValueError):
        SliRule(name="x", endpoint="GET /catalog", kind="latency")


def test_cached_flags_reload_only_after_the_ttl():
    clock = FakeClock()
    raws = iter(['{"added_latency_ms": 1}', '{"added_latency_ms": 2}'])
    calls: list[float] = []

    def load() -> str | None:
        calls.append(clock())
        return next(raws)

    cached = CachedFlags(load, clock)
    assert cached.current().added_latency_ms == 1
    clock.sleep(4.9)
    assert cached.current().added_latency_ms == 1
    clock.sleep(0.1)
    assert cached.current().added_latency_ms == 2
    assert len(calls) == 2


def test_cached_flags_keep_the_last_value_when_loading_fails():
    clock = FakeClock()
    answers: list[str | Exception] = ['{"slow_inventory": true}', TimeoutError("ssm")]

    def load() -> str | None:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    cached = CachedFlags(load, clock, ttl=1.0)
    assert cached.current().slow_inventory
    clock.sleep(2)
    assert cached.current().slow_inventory


def test_cached_flags_default_when_the_first_load_fails():
    def load() -> str | None:
        raise TimeoutError("ssm")

    assert CachedFlags(load, FakeClock()).current() == Flags()


def test_service_code_never_imports_the_responder():
    offenders = [p for p in ORDERS_SRC.rglob("*.py") if "incident_responder" in p.read_text()]
    assert offenders == []


@pytest.mark.parametrize(
    "items",
    [
        [{"sku": "sku-1", "quantity": float("nan")}],
        [{"sku": "sku-1", "price": float("inf")}],
        [{"nested": [{"deep": float("-inf")}]}],
        [{"sku": "x" * (16 * 1024)}],
        [{"sku": f"sku-{i}"} for i in range(51)],
        [],
        [1],
        [None],
        "sku-1",
    ],
    ids=["nan", "inf", "nested-inf", "oversized", "too-many", "empty", "int", "null", "not-a-list"],
)
def test_invalid_checkout_input_is_a_validation_error_not_a_store_failure(items):
    store = MemoryStore()
    status, _, event = run(checkout(items=items), store=store)
    assert (status, event["error_type"], event["ddb_outcome"]) == (400, "ValidationError", "ok")
    assert store.orders == {}


def test_checkout_accepts_up_to_fifty_objects_or_strings():
    items = [{"sku": f"sku-{i}", "quantity": 1.5} for i in range(25)] + [
        f"sku-{i}" for i in range(25)
    ]
    assert run(checkout(items=items))[0] == 200


def test_order_ids_are_unpredictable_and_independent_of_the_shared_rng():
    first = run(checkout(), rng=Random(9))[1]["order_id"]
    second = run(checkout(), rng=Random(9))[1]["order_id"]
    assert first != second
    assert first.startswith("ord_") and len(first) == len("ord_") + 32


def test_orders_are_visible_only_to_their_customer():
    store = MemoryStore()
    order_id = run(checkout(), store=store)[1]["order_id"]
    other = Request(
        method="GET", path=f"/orders/{order_id}", customer_id="cus_99999", customer_tier="free"
    )
    status, _, event = run(other, store=store)
    assert (status, event["error_type"]) == (404, "OrderNotFound")


@pytest.mark.parametrize(
    ("raw", "tier"),
    [("pro", "pro"), ("PRO", "pro"), (" Team ", "team"), ("free", "free"), ("gold", "other")],
)
def test_customer_tier_is_normalised_to_an_allowlist(raw, tier):
    assert Request(method="GET", path="/", customer_id="c", customer_tier=raw).customer_tier == tier


def test_customer_id_is_truncated_to_64_characters():
    request = Request(method="GET", path="/", customer_id="c" * 100, customer_tier="free")
    assert request.customer_id == "c" * 64


def test_ddb_outcome_is_ok_unless_the_store_throttled_or_failed():
    assert run(get("/nowhere"))[2]["ddb_outcome"] == "ok"
    rng = Random(2)
    flags = Flags(bad_build_error_rate=1.0)
    assert run(checkout("pro"), build_id="v42", flags=flags, rng=rng)[2]["ddb_outcome"] == "ok"


def test_unexpected_store_errors_are_reported_to_the_caller():
    reported: list[Exception] = []
    run(checkout(), store=BrokenStore(), on_store_error=reported.append)
    assert [type(e) for e in reported] == [ConnectionError]


def test_cached_flags_report_load_failures():
    errors: list[Exception] = []

    def load() -> str | None:
        raise TimeoutError("ssm")

    assert CachedFlags(load, FakeClock(), on_error=errors.append).current() == Flags()
    assert [type(e) for e in errors] == [TimeoutError]


def test_cached_flags_report_invalid_documents_and_serve_defaults():
    clock = FakeClock()
    raws = iter(['{"slow_inventory": true}', '{"throttle_rate": 7}'])
    errors: list[Exception] = []
    cached = CachedFlags(lambda: next(raws), clock, ttl=1.0, on_error=errors.append)
    assert cached.current().slow_inventory
    clock.sleep(2)
    assert cached.current() == Flags()
    assert [type(e).__name__ for e in errors] == ["ValidationError"]
