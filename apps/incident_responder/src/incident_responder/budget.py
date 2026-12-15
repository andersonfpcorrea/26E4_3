"""Error budget accounting and multi-window burn-rate alerting as pure arithmetic."""

from pydantic import BaseModel

from incident_responder.config import SloSpec

FAST_BURN = 14.4
SLOW_BURN = 6.0


class Counts(BaseModel, frozen=True):
    """Good and total event counts observed over one time window."""

    good: int
    total: int

    @property
    def bad(self) -> int:
        """Events that violated the objective."""
        return self.total - self.good


class WindowCounts(BaseModel, frozen=True):
    """Event counts over the SLO window and the four alerting look-back windows."""

    window: Counts
    h1: Counts
    m5: Counts
    h6: Counts
    m30: Counts


class BudgetStatus(BaseModel, frozen=True):
    """Error budget position and burn alerts of one SLO."""

    slo: str
    target: float
    budget_remaining: float
    burn_rate_1h: float
    burn_rate_5m: float
    burn_rate_6h: float
    burn_rate_30m: float
    fast_burn: bool
    slow_burn: bool
    hours_to_exhaustion: float | None


def burn_rate(counts: Counts, target: float) -> float:
    """Return how many times faster than sustainable the error budget is being spent.

    A rate of 1.0 spends exactly the whole budget over the SLO window; an empty
    window burns nothing.
    """
    if counts.total == 0:
        return 0.0
    return (counts.bad / counts.total) / (1 - target)


def budget_status(spec: SloSpec, counts: WindowCounts) -> BudgetStatus:
    """Evaluate remaining budget, multi-window burn alerts and time to exhaustion.

    Fast burn needs the 1 hour and 5 minute rates at or above 14.4; slow burn
    needs the 6 hour and 30 minute rates at or above 6. Exhaustion extrapolates
    the last hour's bad events against the budget still unspent.
    """
    target = spec.target
    window = counts.window
    allowed_bad = window.total * (1 - target)
    if window.total == 0:
        remaining_fraction = 1.0
    else:
        remaining_fraction = max(0.0, 1 - window.bad / allowed_bad)

    burn_1h = burn_rate(counts.h1, target)
    burn_5m = burn_rate(counts.m5, target)
    burn_6h = burn_rate(counts.h6, target)
    burn_30m = burn_rate(counts.m30, target)

    hours_to_exhaustion = None
    if counts.h1.bad > 0:
        remaining_bad = max(0.0, allowed_bad - window.bad)
        hours_to_exhaustion = remaining_bad / counts.h1.bad

    return BudgetStatus(
        slo=spec.name,
        target=target,
        budget_remaining=remaining_fraction,
        burn_rate_1h=burn_1h,
        burn_rate_5m=burn_5m,
        burn_rate_6h=burn_6h,
        burn_rate_30m=burn_30m,
        fast_burn=burn_1h >= FAST_BURN and burn_5m >= FAST_BURN,
        slow_burn=burn_6h >= SLOW_BURN and burn_30m >= SLOW_BURN,
        hours_to_exhaustion=hours_to_exhaustion,
    )
