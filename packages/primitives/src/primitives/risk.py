from enum import StrEnum

from pydantic import BaseModel, Field

from primitives.capabilities import EffectProfile, Reach


class Likelihood(StrEnum):
    """Ordinal likelihood that an action is the right one, A (most likely) to E (least likely)."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"

    @property
    def index(self) -> int:
        """Numeric position of the likelihood, A=1 through E=5."""
        return "ABCDE".index(self.value) + 1


class RiskLevel(StrEnum):
    """Bucketed outcome of the risk matrix."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXTREME = "extreme"


class RiskContext(BaseModel, frozen=True):
    """Evidence available when judging how likely an action is to be correct.

    backed says whether the task's decision supports this effect: true when it does, false
    when a decision process applies and does not (no decision, or a decision whose cause the
    effect does not mitigate), and None when no decision process applies to the effect.
    """

    decision_score: float | None = Field(default=None, ge=0, le=1)
    succeeded_before: bool = False
    requested_by_human: bool = False
    backed: bool | None = None


class Assessment(BaseModel, frozen=True):
    """Result of the risk matrix: likelihood, effective severity, their product and the level."""

    likelihood: Likelihood
    severity: int
    score: int
    level: RiskLevel


def likelihood_of(context: RiskContext) -> Likelihood:
    """Map decision evidence to a likelihood; human requests are A, unknown scores are C."""
    if context.requested_by_human:
        return Likelihood.A
    score = context.decision_score
    if score is None:
        return Likelihood.C
    if score >= 0.9 and context.succeeded_before:
        return Likelihood.A
    if score >= 0.75:
        return Likelihood.B
    if score >= 0.6:
        return Likelihood.C
    if score >= 0.4:
        return Likelihood.D
    return Likelihood.E


def severity_of(effect: EffectProfile) -> int:
    """Declared severity raised once for global reach or irreversibility, capped at 5."""
    bump = 1 if effect.reach is Reach.ALL or not effect.reversible else 0
    return min(effect.severity + bump, 5)


def level_of(score: int) -> RiskLevel:
    """Bucket a score; values no likelihood-times-severity product yields raise ValueError."""
    if 1 <= score <= 4:
        return RiskLevel.LOW
    if 5 <= score <= 9:
        return RiskLevel.MEDIUM
    if 10 <= score <= 16:
        return RiskLevel.HIGH
    if 20 <= score <= 25:
        return RiskLevel.EXTREME
    raise ValueError(f"score {score} is not a product of likelihood and severity")


def assess(effect: EffectProfile, context: RiskContext) -> Assessment:
    """Deterministically combine an effect profile and decision context into an Assessment."""
    likelihood = likelihood_of(context)
    severity = severity_of(effect)
    score = likelihood.index * severity
    return Assessment(likelihood=likelihood, severity=severity, score=score, level=level_of(score))
