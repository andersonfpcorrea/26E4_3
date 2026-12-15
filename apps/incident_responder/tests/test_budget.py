import pytest
from incident_responder.budget import Counts, WindowCounts, budget_status, burn_rate
from incident_responder.config import SloSpec

SPEC = SloSpec(
    name="a",
    service="orders",
    endpoint="POST /checkout",
    kind="availability",
    target=0.999,
    window_hours=24,
)


def test_burn_rate_definition():
    assert burn_rate(Counts(good=980, total=1000), 0.999) == pytest.approx(20.0)
    assert burn_rate(Counts(good=0, total=0), 0.999) == 0.0


def test_fast_burn_needs_both_windows():
    hot, cold = Counts(good=980, total=1000), Counts(good=1000, total=1000)
    s = budget_status(
        SPEC,
        WindowCounts(window=Counts(good=99_000, total=100_000), h1=hot, m5=cold, h6=cold, m30=cold),
    )
    assert not s.fast_burn
    s = budget_status(
        SPEC,
        WindowCounts(window=Counts(good=99_950, total=100_000), h1=hot, m5=hot, h6=cold, m30=cold),
    )
    assert s.fast_burn and s.budget_remaining == pytest.approx(0.5)


def test_slow_burn_needs_both_windows():
    warm, cold = Counts(good=990, total=1000), Counts(good=1000, total=1000)
    window = Counts(good=99_950, total=100_000)
    assert not budget_status(
        SPEC, WindowCounts(window=window, h1=cold, m5=cold, h6=warm, m30=cold)
    ).slow_burn
    assert budget_status(
        SPEC, WindowCounts(window=window, h1=cold, m5=cold, h6=warm, m30=warm)
    ).slow_burn


def test_exhaustion_extrapolation():
    s = budget_status(
        SPEC,
        WindowCounts(
            window=Counts(good=99_950, total=100_000),
            h1=Counts(good=990, total=1000),
            m5=Counts(good=1, total=1),
            h6=Counts(good=1, total=1),
            m30=Counts(good=1, total=1),
        ),
    )
    assert s.hours_to_exhaustion == pytest.approx(5.0)


def test_no_exhaustion_without_recent_bad_events():
    ok = Counts(good=1000, total=1000)
    s = budget_status(
        SPEC,
        WindowCounts(window=Counts(good=99_950, total=100_000), h1=ok, m5=ok, h6=ok, m30=ok),
    )
    assert s.hours_to_exhaustion is None


def test_budget_floor_and_empty_window():
    empty = Counts(good=0, total=0)
    spent = budget_status(
        SPEC,
        WindowCounts(window=Counts(good=0, total=10), h1=empty, m5=empty, h6=empty, m30=empty),
    )
    assert spent.budget_remaining == 0.0
    fresh = budget_status(SPEC, WindowCounts(window=empty, h1=empty, m5=empty, h6=empty, m30=empty))
    assert fresh.budget_remaining == 1.0
