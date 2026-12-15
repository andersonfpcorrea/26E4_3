from incident_responder.bubbleup import bubbleup
from incident_responder.world import DIMENSIONS


def test_isolates_build_and_tier(world):
    bad = [e for e in world.events_between(1800, 3600) if e["status"] >= 500]
    base = world.events_between(0, 1700)
    top = bubbleup(bad, base, DIMENSIONS, top=3)
    assert {(c.dimension, c.value) for c in top[:2]} == {
        ("build_id", "v42"),
        ("customer_tier", "pro"),
    }
    lifts = {(c.dimension, c.value): c.lift for c in top}
    assert lifts[("build_id", "v42")] > 0.9
    assert lifts[("customer_tier", "pro")] > 0.9


def test_empty_windows_give_nothing():
    assert (
        bubbleup([], [{"a": 1}], ["a"]) == []
        and bubbleup([{"a": 1}], [], ["a"])[0].baseline_share == 0.0
    )


def test_skips_identifiers(world):
    bad = world.events_between(1800, 3600)
    assert all(
        c.dimension not in {"request_id", "customer_id"}
        for c in bubbleup(bad, bad[:10], DIMENSIONS, top=50)
    )


def test_skips_continuous_measurements(world):
    bad = world.events_between(1800, 3600)
    found = {c.dimension for c in bubbleup(bad, bad[:10], DIMENSIONS, top=500)}
    assert not found & {"duration_ms", "ddb_latency_ms"}


def test_only_positive_lift_sorted_with_ties_broken():
    anomaly = [{"a": "x", "b": "y"}, {"a": "x", "b": "y"}]
    baseline = [{"a": "x", "b": "z"}, {"a": "q", "b": "y"}]
    result = bubbleup(anomaly, baseline, ["a", "b"])
    assert [(c.dimension, c.value) for c in result] == [("a", "x"), ("b", "y")]
    assert all(c.lift > 0 for c in result)
    assert result[0].lift == 0.5
