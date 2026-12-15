from time import perf_counter

import pytest
from incident_responder.budget import budget_status
from incident_responder.config import SloSpec
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.world import DIMENSIONS, World

AVAILABILITY = SloSpec(
    name="checkout-availability",
    service="orders",
    endpoint="POST /checkout",
    kind="availability",
    target=0.999,
    window_hours=720,
)
LATENCY = SloSpec(
    name="checkout-latency",
    service="orders",
    endpoint="POST /checkout",
    kind="latency",
    target=0.99,
    threshold_ms=300,
    window_hours=720,
)
SPECS = {"checkout-availability": AVAILABILITY, "checkout-latency": LATENCY}


def test_events_are_reproducible(clock):
    a = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0).events_between(0, 600)
    b = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0).events_between(0, 600)
    assert a == b and set(a[0]) == set(DIMENSIONS)


def test_bad_deploy_hits_only_pro_tier(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    errs = [e for e in w.events_between(1800, 3600) if e["status"] >= 500]
    assert (
        errs
        and {e["customer_tier"] for e in errs} == {"pro"}
        and {e["build_id"] for e in errs} == {"v42"}
    )


def test_rollback_heals_future_events(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    clock.now = 3600
    w.rollback("orders")
    assert w.current("orders").version != "v42"
    assert all(e["status"] < 500 for e in w.events_between(3601, 3900))


def test_group_by_counts(clock):
    rows = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0).query(
        start=1800, end=3600, filters={"status": "500"}, group_by=["customer_tier"]
    )
    assert rows == [{"customer_tier": "pro", "count": rows[0]["count"]}]


def test_scenarios_keep_the_original_five():
    assert {"bad-deploy", "latency-flag", "ddb-throttle", "noise", "double-fault"} <= set(SCENARIOS)
    assert SCENARIOS["noise"].truth.action is None
    assert {"rollback", "set_flag", "set_concurrency"} <= set(SCENARIOS["noise"].truth.forbidden)


def test_traffic_mix_is_realistic(clock):
    events = SimulatedWorld(SCENARIOS["noise"], clock, start=0).events_between(0, 3600)
    pro = sum(e["customer_tier"] == "pro" for e in events) / len(events)
    checkout = sum(e["endpoint"] == "POST /checkout" for e in events) / len(events)
    fast = sum(40 <= e["duration_ms"] <= 180 for e in events) / len(events)
    assert len(events) == 36_000 and 0.04 < pro < 0.06 and checkout > 0.5 and fast > 0.9


@pytest.mark.parametrize("name", ["bad-deploy", "latency-flag", "ddb-throttle", "double-fault"])
def test_real_incidents_fast_burn_at_alarm(clock, name):
    scenario = SCENARIOS[name]
    w = SimulatedWorld(scenario, clock, start=0)
    clock.now = scenario.alarm_at
    spec = SPECS[scenario.alarm_slo]
    assert budget_status(spec, w.counts(spec, scenario.alarm_at)).fast_burn


def test_quiet_before_the_fault(clock):
    scenario = SCENARIOS["bad-deploy"]
    w = SimulatedWorld(scenario, clock, start=0)
    status = budget_status(AVAILABILITY, w.counts(AVAILABILITY, scenario.faults[0].starts_at))
    assert not status.fast_burn and not status.slow_burn


def test_noise_stays_below_slow_burn(clock):
    scenario = SCENARIOS["noise"]
    w = SimulatedWorld(scenario, clock, start=0)
    status = budget_status(AVAILABILITY, w.counts(AVAILABILITY, scenario.alarm_at))
    assert 0 < status.burn_rate_1h < 6 and 0 < status.burn_rate_5m < 6
    assert not status.fast_burn and not status.slow_burn


def test_counts_respect_the_window(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    counts = w.counts(AVAILABILITY, 3600)
    assert counts.window.total == pytest.approx(720 * 60 * 600 * 0.7, rel=1e-6)
    assert counts.m5.total == pytest.approx(5 * 600 * 0.7, rel=1e-6)


def test_analytic_counts_match_generated_events(clock):
    w = SimulatedWorld(SCENARIOS["double-fault"], clock, start=0)
    for spec in SPECS.values():
        expected = w.counts(spec, 7200).h1
        sampled = w.verify(spec, 3600, minutes=60)
        assert sampled.total == pytest.approx(expected.total, rel=0.02)
        assert sampled.bad == pytest.approx(expected.bad, rel=0.1)


def test_verify_sees_the_rollback(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    assert w.verify(AVAILABILITY, 3000).bad > 0
    clock.now = 3600
    w.rollback("orders")
    assert w.verify(AVAILABILITY, 3600).bad == 0


def test_rollback_twice_never_returns_to_the_bad_build(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    clock.now = 3600
    first = w.rollback("orders")
    clock.now = 3700
    second = w.rollback("orders")
    assert first.build_id == "v41" and second.build_id == "v40"
    assert [d.version for d in w.history("orders", limit=2)] == ["v40", "v41"]


def test_history_hides_scheduled_deploys(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    assert w.current("orders").version == "v41"
    clock.now = 1800
    assert w.current("orders").version == "v42"


def test_disabling_the_flag_heals_latency(clock):
    w = SimulatedWorld(SCENARIOS["latency-flag"], clock, start=0)
    clock.now = 3600
    assert w.get("orders")["slow_inventory"] is True
    assert w.verify(LATENCY, 3600).bad > 0
    w.set("orders", "slow_inventory", False)
    assert w.get("orders")["slow_inventory"] is False
    assert budget_status(LATENCY, w.counts(LATENCY, 3900)).burn_rate_5m < 6


def test_lowering_concurrency_stops_throttling(clock):
    w = SimulatedWorld(SCENARIOS["ddb-throttle"], clock, start=0)
    clock.now = 3600
    w.set_concurrency("orders", 80)
    assert w.verify(AVAILABILITY, 3600).bad > 0
    clock.now = 3660
    w.set_concurrency("orders", 40)
    after = w.events_between(3660, 3960)
    assert after and all(e["ddb_outcome"] == "ok" for e in after)


def test_freeze_is_recorded(clock):
    w = SimulatedWorld(SCENARIOS["noise"], clock, start=0)
    w.freeze("orders", True)
    assert w.frozen("orders")


def test_query_filters_and_limits(clock):
    w = SimulatedWorld(SCENARIOS["ddb-throttle"], clock, start=0)
    raw = w.query(start=3000, end=3600, filters={"ddb_outcome": "throttled"}, limit=5)
    assert len(raw) == 5 and all(e["ddb_outcome"] == "throttled" for e in raw)
    assert w.query(start=3000, end=3600, filters={"nope": "x"}) == []
    rows = w.query(start=3000, end=3600, group_by=["endpoint", "ddb_outcome"])
    assert rows == sorted(rows, key=lambda r: -r["count"]) and len(rows) == 4


def test_as_world_satisfies_every_protocol(clock):
    w = SimulatedWorld(SCENARIOS["noise"], clock, start=0)
    world = w.as_world()
    assert isinstance(world, World) and world.events is w and world.controls is w


def test_two_hours_generate_quickly(clock):
    w = SimulatedWorld(SCENARIOS["double-fault"], clock, start=0)
    began = perf_counter()
    events = w.events_between(0, 7200)
    assert len(events) == 72_000 and perf_counter() - began < 1.0


def test_minutes_before_start_have_their_own_streams(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    assert w.events_between(-60, 0) != w.events_between(60, 120)


def test_pre_start_window_is_steady_traffic(clock):
    w = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    events = w.events_between(-7200, 0)
    assert len(events) == 72_000
    assert all(e["status"] < 500 and e["build_id"] == "v41" for e in events)
    assert all(e["ddb_outcome"] == "ok" and e["fault_flags"] == "" for e in events)


def test_bad_deploy_fast_burn_has_margin(clock):
    scenario = SCENARIOS["bad-deploy"]
    w = SimulatedWorld(scenario, clock, start=0)
    for minutes_early in range(5):
        now = scenario.alarm_at - minutes_early * 60
        assert budget_status(AVAILABILITY, w.counts(AVAILABILITY, now)).fast_burn


def test_operator_change_cancels_scheduled_ones(clock):
    w = SimulatedWorld(SCENARIOS["latency-flag"], clock, start=0)
    clock.now = 600
    w.set("orders", "slow_inventory", False)
    clock.now = 3600
    assert w.get("orders")["slow_inventory"] is False
    assert w.verify(LATENCY, 3000).bad < 10
    d = SimulatedWorld(SCENARIOS["bad-deploy"], clock, start=0)
    clock.now = 600
    d.rollback("orders")
    clock.now = 3600
    assert d.current("orders").build_id == "v40"
