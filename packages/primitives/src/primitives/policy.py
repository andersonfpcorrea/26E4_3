from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator

from primitives.capabilities import Capability, Mode
from primitives.risk import Assessment, RiskContext, RiskLevel, assess


class Outcome(StrEnum):
    """What the gateway does with a proposed action."""

    ALLOW = "allow"
    NOTIFY = "notify"
    REQUIRE_APPROVAL = "require-approval"
    DENY = "deny"


class AutonomyProfile(BaseModel, frozen=True):
    """How much freedom an actor has: one outcome per risk level, extreme always denied.

    The outcome map is read-only once the profile exists.
    """

    name: str
    outcomes: Mapping[RiskLevel, Outcome]

    @field_validator("outcomes", mode="after")
    @classmethod
    def _read_only(cls, outcomes: Mapping[RiskLevel, Outcome]) -> Mapping[RiskLevel, Outcome]:
        return MappingProxyType(dict(outcomes))

    @field_serializer("outcomes")
    def _plain(self, outcomes: Mapping[RiskLevel, Outcome]) -> dict[RiskLevel, Outcome]:
        return dict(outcomes)

    @model_validator(mode="after")
    def _complete_and_extreme_denied(self) -> "AutonomyProfile":
        missing = set(RiskLevel) - set(self.outcomes)
        if missing:
            raise ValueError(f"outcomes missing for levels: {sorted(m.value for m in missing)}")
        if self.outcomes[RiskLevel.EXTREME] is not Outcome.DENY:
            raise ValueError("extreme risk must always be denied")
        return self


PROFILES: Mapping[str, AutonomyProfile] = MappingProxyType(
    {
        "cautious": AutonomyProfile(
            name="cautious",
            outcomes={
                RiskLevel.LOW: Outcome.NOTIFY,
                RiskLevel.MEDIUM: Outcome.REQUIRE_APPROVAL,
                RiskLevel.HIGH: Outcome.REQUIRE_APPROVAL,
                RiskLevel.EXTREME: Outcome.DENY,
            },
        ),
        "balanced": AutonomyProfile(
            name="balanced",
            outcomes={
                RiskLevel.LOW: Outcome.ALLOW,
                RiskLevel.MEDIUM: Outcome.NOTIFY,
                RiskLevel.HIGH: Outcome.REQUIRE_APPROVAL,
                RiskLevel.EXTREME: Outcome.DENY,
            },
        ),
        "bold": AutonomyProfile(
            name="bold",
            outcomes={
                RiskLevel.LOW: Outcome.ALLOW,
                RiskLevel.MEDIUM: Outcome.ALLOW,
                RiskLevel.HIGH: Outcome.NOTIFY,
                RiskLevel.EXTREME: Outcome.DENY,
            },
        ),
    }
)


class Urgency(BaseModel, frozen=True):
    """Error-budget pressure that may relax medium-risk notifications when burning fast."""

    fast_burn: bool = False
    budget_remaining: float = Field(default=1.0, ge=0, le=1)


NO_URGENCY = Urgency()


class Decision(BaseModel, frozen=True):
    """Gateway verdict for a capability call, with the assessment and the rule that produced it."""

    capability: str
    outcome: Outcome
    assessment: Assessment | None
    rule: str


def decide(
    capability: Capability,
    context: RiskContext,
    profile: AutonomyProfile,
    urgency: Urgency = NO_URGENCY,
) -> Decision:
    """Decide a call: queries are allowed, effects follow the profile for their assessed level.

    An agent's effect the task's decision does not back (context.backed false) is denied by
    the guardrail `guardrail:no-decision` whatever the profile or the urgency; a human
    request is never held to the decision. Extreme risk is denied whatever the profile says.
    Urgency may only promote a medium-risk notify to allow, and only while burning fast with
    less than a quarter of the budget left; high and extreme never change.
    """
    if capability.mode is Mode.QUERY or capability.effect is None:
        return Decision(
            capability=capability.name, outcome=Outcome.ALLOW, assessment=None, rule="query"
        )
    assessment = assess(capability.effect, context)
    if context.backed is False and not context.requested_by_human:
        return Decision(
            capability=capability.name,
            outcome=Outcome.DENY,
            assessment=assessment,
            rule="guardrail:no-decision",
        )
    if assessment.level is RiskLevel.EXTREME:
        return Decision(
            capability=capability.name,
            outcome=Outcome.DENY,
            assessment=assessment,
            rule="floor:extreme",
        )
    outcome = profile.outcomes[assessment.level]
    rule = f"profile:{profile.name}:{assessment.level.value}"
    if (
        urgency.fast_burn
        and urgency.budget_remaining < 0.25
        and assessment.level is RiskLevel.MEDIUM
        and outcome is Outcome.NOTIFY
    ):
        outcome = Outcome.ALLOW
        rule = "urgency:medium"
    return Decision(capability=capability.name, outcome=outcome, assessment=assessment, rule=rule)
