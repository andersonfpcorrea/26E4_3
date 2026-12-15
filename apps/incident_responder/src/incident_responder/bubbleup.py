from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

SKIPPED_DIMENSIONS = frozenset({"request_id", "customer_id", "duration_ms", "ddb_latency_ms"})


class Contribution(BaseModel, frozen=True):
    """One dimension value and how much more common it is in the anomaly than in the baseline."""

    dimension: str
    value: str
    anomaly_share: float
    baseline_share: float
    lift: float


def _shares(events: Sequence[Mapping[str, Any]], dimension: str) -> dict[str, float]:
    counts = Counter(str(event[dimension]) for event in events if dimension in event)
    total = len(events)
    return {value: count / total for value, count in counts.items()}


def bubbleup(
    anomaly: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    dimensions: Sequence[str],
    top: int = 5,
) -> list[Contribution]:
    """Rank the dimension values that best separate anomalous events from baseline events.

    For every categorical dimension and value, the share of events carrying it is
    computed in each window and lift is the anomaly share minus the baseline share.
    Only values with positive lift are returned, highest lift first, ties broken by
    dimension then value. Values are compared as strings. Identifiers (request_id,
    customer_id) and high-cardinality measurements (duration_ms, ddb_latency_ms) are
    skipped. An empty anomaly window yields no contributions; an empty baseline
    yields baseline shares of zero.
    """
    if not anomaly:
        return []
    found: list[Contribution] = []
    for dimension in dimensions:
        if dimension in SKIPPED_DIMENSIONS:
            continue
        anomaly_shares = _shares(anomaly, dimension)
        baseline_shares = _shares(baseline, dimension) if baseline else {}
        for value, share in anomaly_shares.items():
            base = baseline_shares.get(value, 0.0)
            if share - base > 0:
                found.append(
                    Contribution(
                        dimension=dimension,
                        value=value,
                        anomaly_share=share,
                        baseline_share=base,
                        lift=share - base,
                    )
                )
    found.sort(key=lambda c: (-c.lift, c.dimension, c.value))
    return found[:top]
