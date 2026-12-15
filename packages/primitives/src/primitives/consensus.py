from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, Field

_TOLERANCE = 1e-9


class Verdict(StrEnum):
    """Outcome of checking a claim against evidence, scaling how much the claim counts."""

    SUPPORTED = "supported"
    CONTESTED = "contested"
    REFUTED = "refuted"

    @property
    def factor(self) -> float:
        """Multiplier applied to a claim's weighted confidence under this verdict."""
        return _FACTORS[self]


_FACTORS = {Verdict.SUPPORTED: 1.0, Verdict.CONTESTED: 0.5, Verdict.REFUTED: 0.0}


class Claim(BaseModel, frozen=True):
    """An actor's assertion that a hypothesis holds, with its confidence and evidence."""

    actor: str
    hypothesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: tuple[str, ...] = ()


class ConsensusResult(BaseModel, frozen=True):
    """Outcome of a consensus round: the leading hypothesis, its share and the deciding rule."""

    decided: bool
    hypothesis: str | None
    score: float
    scores: dict[str, float]
    rule: str


def weighted_consensus(
    claims: Sequence[Claim],
    verdicts: Mapping[int, Verdict],
    weights: Mapping[str, float] | None = None,
    threshold: float = 0.6,
    margin: float = 0.2,
) -> ConsensusResult:
    """Decide among competing hypotheses by verdict-adjusted, actor-weighted confidence.

    Each claim contributes weight(actor) * confidence * verdict factor to its hypothesis;
    claims without a verdict count as supported, actors without a weight count 1.0 and
    negative weights count as zero. Scores are normalized into shares of the total support.
    The leader wins only when its share reaches the threshold and leads the runner-up by at
    least the margin; otherwise the result is undecided and names the rule that blocked it.
    Verdicts are keyed by claim index; an index naming no claim raises ValueError.
    """
    unknown = sorted(index for index in verdicts if not 0 <= index < len(claims))
    if unknown:
        raise ValueError(f"verdicts for claims that do not exist: {unknown}")
    if not claims:
        return ConsensusResult(
            decided=False, hypothesis=None, score=0.0, scores={}, rule="no-claims"
        )
    weights = weights or {}
    support: dict[str, float] = {}
    for index, claim in enumerate(claims):
        verdict = verdicts.get(index, Verdict.SUPPORTED)
        weight = max(weights.get(claim.actor, 1.0), 0.0)
        support[claim.hypothesis] = (
            support.get(claim.hypothesis, 0.0) + weight * claim.confidence * verdict.factor
        )
    total = sum(support.values())
    if total <= 0.0:
        return ConsensusResult(
            decided=False,
            hypothesis=None,
            score=0.0,
            scores=dict.fromkeys(support, 0.0),
            rule="no-support",
        )
    scores = {hypothesis: value / total for hypothesis, value in support.items()}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    leader, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if top + _TOLERANCE < threshold:
        rule = "below-threshold"
    elif top - second + _TOLERANCE < margin:
        rule = "insufficient-margin"
    else:
        rule = "decided"
    return ConsensusResult(
        decided=rule == "decided", hypothesis=leader, score=top, scores=scores, rule=rule
    )
