import pytest
from primitives.policy import PROFILES, AutonomyProfile, Outcome, Urgency, decide
from primitives.risk import RiskContext, RiskLevel
from pydantic import ValidationError


def test_balanced_rollback_requires_approval(rollback_cap):
    d = decide(rollback_cap, RiskContext(decision_score=0.81), PROFILES["balanced"])
    assert d.outcome is Outcome.REQUIRE_APPROVAL and d.rule == "profile:balanced:high"


def test_urgency_never_unlocks_high(rollback_cap):
    d = decide(
        rollback_cap,
        RiskContext(decision_score=0.81),
        PROFILES["balanced"],
        Urgency(fast_burn=True, budget_remaining=0.1),
    )
    assert d.outcome is Outcome.REQUIRE_APPROVAL


def test_urgency_promotes_medium(flag_cap):
    d = decide(
        flag_cap,
        RiskContext(decision_score=0.7),
        PROFILES["balanced"],
        Urgency(fast_burn=True, budget_remaining=0.1),
    )
    assert d.outcome is Outcome.ALLOW and d.rule == "urgency:medium"


def test_extreme_cannot_be_configured_away():
    with pytest.raises(ValidationError):
        AutonomyProfile(
            name="x",
            outcomes={
                RiskLevel.LOW: Outcome.ALLOW,
                RiskLevel.MEDIUM: Outcome.ALLOW,
                RiskLevel.HIGH: Outcome.ALLOW,
                RiskLevel.EXTREME: Outcome.ALLOW,
            },
        )


def test_profile_requires_all_levels():
    with pytest.raises(ValidationError):
        AutonomyProfile(name="x", outcomes={RiskLevel.EXTREME: Outcome.DENY})


def test_query_always_allowed(query_cap):
    d = decide(query_cap, RiskContext(), PROFILES["cautious"])
    assert d.outcome is Outcome.ALLOW and d.rule == "query" and d.assessment is None


@pytest.mark.parametrize("budget", [-0.1, 1.1])
def test_budget_remaining_is_a_fraction(budget):
    with pytest.raises(ValidationError):
        Urgency(budget_remaining=budget)


def test_extreme_is_denied_even_by_an_unvalidated_profile(rollback_cap):
    rogue = AutonomyProfile.model_construct(
        name="rogue", outcomes=dict.fromkeys(RiskLevel, Outcome.ALLOW)
    )
    d = decide(rollback_cap, RiskContext(decision_score=0.1), rogue)
    assert d.outcome is Outcome.DENY and d.rule == "floor:extreme"


def test_profile_outcomes_are_immutable():
    with pytest.raises(TypeError):
        PROFILES["balanced"].outcomes[RiskLevel.HIGH] = Outcome.ALLOW


def test_profiles_are_read_only():
    with pytest.raises(TypeError):
        PROFILES["reckless"] = PROFILES["bold"]


def test_budget_at_exactly_a_quarter_does_not_promote(flag_cap):
    d = decide(
        flag_cap,
        RiskContext(decision_score=0.7),
        PROFILES["balanced"],
        Urgency(fast_burn=True, budget_remaining=0.25),
    )
    assert d.outcome is Outcome.NOTIFY and d.rule == "profile:balanced:medium"


def test_fast_burn_without_low_budget_does_not_promote(flag_cap):
    d = decide(
        flag_cap,
        RiskContext(decision_score=0.7),
        PROFILES["balanced"],
        Urgency(fast_burn=True, budget_remaining=0.9),
    )
    assert d.outcome is Outcome.NOTIFY


@pytest.mark.parametrize(
    "profile,expected", [("cautious", Outcome.REQUIRE_APPROVAL), ("bold", Outcome.ALLOW)]
)
def test_urgency_leaves_other_profiles_medium_unchanged(flag_cap, profile, expected):
    d = decide(
        flag_cap,
        RiskContext(decision_score=0.7),
        PROFILES[profile],
        Urgency(fast_burn=True, budget_remaining=0.1),
    )
    assert d.outcome is expected and d.rule == f"profile:{profile}:medium"


def test_profile_round_trips_through_json():
    profile = PROFILES["balanced"]
    assert AutonomyProfile.model_validate(profile.model_dump(mode="json")) == profile


@pytest.mark.parametrize("profile", ["cautious", "balanced", "bold"])
def test_an_effect_the_decision_does_not_back_is_denied(flag_cap, profile):
    d = decide(flag_cap, RiskContext(decision_score=0.95, backed=False), PROFILES[profile])
    assert d.outcome is Outcome.DENY and d.rule == "guardrail:no-decision"


def test_urgency_never_lifts_the_no_decision_guardrail(flag_cap):
    d = decide(
        flag_cap,
        RiskContext(decision_score=0.7, backed=False),
        PROFILES["bold"],
        Urgency(fast_burn=True, budget_remaining=0.1),
    )
    assert d.outcome is Outcome.DENY and d.rule == "guardrail:no-decision"


@pytest.mark.parametrize("backed", [True, None])
def test_backed_or_unjudged_effects_follow_the_profile(flag_cap, backed):
    d = decide(flag_cap, RiskContext(decision_score=0.7, backed=backed), PROFILES["balanced"])
    assert d.outcome is Outcome.NOTIFY and d.rule == "profile:balanced:medium"


def test_a_human_request_is_not_held_to_the_decision(flag_cap):
    d = decide(flag_cap, RiskContext(backed=False, requested_by_human=True), PROFILES["balanced"])
    assert d.outcome is Outcome.ALLOW


def test_queries_are_never_held_to_the_decision(query_cap):
    d = decide(query_cap, RiskContext(backed=False), PROFILES["cautious"])
    assert d.outcome is Outcome.ALLOW and d.rule == "query"
