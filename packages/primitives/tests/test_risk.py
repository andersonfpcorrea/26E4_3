import pytest
from primitives.capabilities import EffectProfile, Reach
from primitives.risk import (
    Assessment,
    Likelihood,
    RiskContext,
    RiskLevel,
    assess,
    level_of,
    likelihood_of,
    severity_of,
)

ROLLBACK = EffectProfile(severity=4, reach=Reach.ALL, reversible=True)


def test_demo_rollback_is_high():
    a = assess(ROLLBACK, RiskContext(decision_score=0.81))
    assert (a.likelihood, a.severity, a.score, a.level) == (
        Likelihood.B,
        5,
        10,
        RiskLevel.HIGH,
    )
    assert isinstance(a, Assessment)


def test_no_score_defaults_to_c():
    assert likelihood_of(RiskContext()) is Likelihood.C


def test_human_request_is_a():
    assert likelihood_of(RiskContext(decision_score=0.1, requested_by_human=True)) is Likelihood.A


def test_a_requires_track_record():
    assert likelihood_of(RiskContext(decision_score=0.95)) is Likelihood.B
    assert likelihood_of(RiskContext(decision_score=0.95, succeeded_before=True)) is Likelihood.A


@pytest.mark.parametrize(
    "score,expected",
    [(0.75, Likelihood.B), (0.6, Likelihood.C), (0.4, Likelihood.D), (0.39, Likelihood.E)],
)
def test_likelihood_bands(score, expected):
    assert likelihood_of(RiskContext(decision_score=score)) is expected


def test_likelihood_index():
    assert [x.index for x in Likelihood] == [1, 2, 3, 4, 5]


def test_severity_single_increment_and_cap():
    assert severity_of(EffectProfile(severity=4, reach=Reach.ALL, reversible=False)) == 5
    assert severity_of(EffectProfile(severity=2, reach=Reach.SERVICE, reversible=True)) == 2
    assert severity_of(EffectProfile(severity=2, reach=Reach.ALL, reversible=False)) == 3
    assert severity_of(EffectProfile(severity=5, reach=Reach.ALL, reversible=False)) == 5


@pytest.mark.parametrize(
    "score,level",
    [
        (1, "low"),
        (4, "low"),
        (5, "medium"),
        (9, "medium"),
        (10, "high"),
        (16, "high"),
        (20, "extreme"),
        (25, "extreme"),
    ],
)
def test_levels(score, level):
    assert level_of(score) is RiskLevel(level)


@pytest.mark.parametrize("score", [0, 17, 18, 19, 26])
def test_levels_reject_impossible_scores(score):
    with pytest.raises(ValueError):
        level_of(score)


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_decision_score_is_a_probability(score):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RiskContext(decision_score=score)
