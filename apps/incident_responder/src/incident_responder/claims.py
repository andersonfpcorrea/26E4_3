"""Total parsing of the analyst and skeptic JSON contracts into consensus inputs.

Model output is untrusted: any JSON value may arrive where a contract object is expected.
Parsing never raises; every entry that breaks its contract is dropped, so a malformed
answer weakens the consensus instead of crashing the investigation.
"""

from collections.abc import Mapping
from typing import Any

from primitives.consensus import Claim, Verdict

CAUSES: tuple[str, ...] = (
    "bad-deploy",
    "latency-flag",
    "ddb-throttle",
    "capacity",
    "no-incident",
    "unknown",
)

_VERDICTS = {verdict.value: verdict for verdict in Verdict}


def parse_claims(actor: str, payload: Mapping[str, Any]) -> list[Claim]:
    """Claims of actor from an analyst answer `{"claims": [{"cause", "confidence", ...}]}`.

    Each claim's hypothesis is its canonical cause, so differently worded hypotheses for the
    same cause from different actors add up in consensus; one actor counts once per cause,
    keeping its highest-confidence claim, the first one on ties, at the place where the cause
    first appeared. An entry is kept only when its cause is one of CAUSES and its confidence
    is a real number in 0..1 (booleans excluded, -0.0 read as 0.0); its evidence keeps the
    string items of an `evidence` list and is empty otherwise.
    """
    claims: dict[str, Claim] = {}
    for entry in _entries(payload, "claims"):
        cause = entry.get("cause")
        confidence = entry.get("confidence")
        if not isinstance(cause, str) or cause not in CAUSES or not _probability(confidence):
            continue
        kept = claims.get(cause)
        if kept is not None and kept.confidence >= confidence:
            continue
        claims[cause] = Claim(
            actor=actor,
            hypothesis=cause,
            confidence=abs(float(confidence)),
            evidence=_evidence(entry.get("evidence")),
        )
    return list(claims.values())


def parse_verdicts(payload: Mapping[str, Any], count: int) -> dict[int, Verdict]:
    """Verdicts by claim index from a skeptic answer `{"verdicts": [{"index", "verdict"}]}`.

    An entry is kept only when its index is an integer (booleans excluded) naming one of the
    count claims and its verdict is "supported", "contested" or "refuted". When an index is
    judged twice, the first verdict stands.
    """
    verdicts: dict[int, Verdict] = {}
    for entry in _entries(payload, "verdicts"):
        index = entry.get("index")
        verdict = entry.get("verdict")
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < count:
            continue
        if not isinstance(verdict, str) or verdict not in _VERDICTS or index in verdicts:
            continue
        verdicts[index] = _VERDICTS[verdict]
    return verdicts


def _entries(payload: Any, key: str) -> list[Mapping[str, Any]]:
    """The object items of the list under key, or nothing when the shape is wrong."""
    if not isinstance(payload, Mapping):
        return []
    items = payload.get(key)
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _probability(value: Any) -> bool:
    """Whether value is a real number, not a boolean, within 0..1."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return 0 <= value <= 1


def _evidence(value: Any) -> tuple[str, ...]:
    """The string items of an evidence list; anything else yields no evidence."""
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))
