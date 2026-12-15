import pytest
from primitives.consensus import Claim, Verdict, weighted_consensus


def test_consensus_decides_with_margin():
    claims = [
        Claim(actor="logs", hypothesis="deploy v42", confidence=0.9),
        Claim(actor="metrics", hypothesis="deploy v42", confidence=0.7),
        Claim(actor="change", hypothesis="dynamodb throttling", confidence=0.6),
    ]
    r = weighted_consensus(claims, {2: Verdict.REFUTED})
    assert r.decided and r.hypothesis == "deploy v42" and r.score == pytest.approx(1.0)


def test_consensus_escalates_on_tie():
    claims = [
        Claim(actor="a", hypothesis="x", confidence=0.8),
        Claim(actor="b", hypothesis="y", confidence=0.8),
    ]
    assert not weighted_consensus(claims, {}).decided


def test_tie_reports_below_threshold_with_normalized_scores():
    claims = [
        Claim(actor="a", hypothesis="x", confidence=0.8),
        Claim(actor="b", hypothesis="y", confidence=0.8),
    ]
    r = weighted_consensus(claims, {})
    assert r.rule == "below-threshold"
    assert r.scores == pytest.approx({"x": 0.5, "y": 0.5})


def test_no_claims_is_undecided():
    r = weighted_consensus([], {})
    assert (r.decided, r.hypothesis, r.score, r.scores, r.rule) == (
        False,
        None,
        0.0,
        {},
        "no-claims",
    )


def test_all_refuted_is_no_support():
    claims = [Claim(actor="a", hypothesis="x", confidence=0.9)]
    r = weighted_consensus(claims, {0: Verdict.REFUTED})
    assert (r.decided, r.score, r.rule) == (False, 0.0, "no-support")


def test_weights_and_contested_verdicts_shift_the_decision():
    claims = [
        Claim(actor="junior", hypothesis="x", confidence=1.0),
        Claim(actor="senior", hypothesis="y", confidence=1.0),
    ]
    r = weighted_consensus(claims, {0: Verdict.CONTESTED}, weights={"senior": 3.0})
    assert r.decided and r.hypothesis == "y"
    assert r.scores == pytest.approx({"x": 0.5 / 3.5, "y": 3.0 / 3.5})


def test_margin_is_inclusive_at_the_boundary():
    claims = [
        Claim(actor="a", hypothesis="x", confidence=0.6),
        Claim(actor="b", hypothesis="y", confidence=0.4),
    ]
    r = weighted_consensus(claims, {})
    assert r.decided and r.rule == "decided"


def test_insufficient_margin_is_undecided():
    claims = [
        Claim(actor="a", hypothesis="x", confidence=0.65),
        Claim(actor="b", hypothesis="y", confidence=0.35),
    ]
    r = weighted_consensus(claims, {}, margin=0.4)
    assert not r.decided and r.rule == "insufficient-margin" and r.hypothesis == "x"


def test_verdict_factors():
    assert [v.factor for v in Verdict] == [1.0, 0.5, 0.0]


@pytest.mark.parametrize("index", [-1, 1])
def test_verdict_for_unknown_claim_is_rejected(index):
    claims = [Claim(actor="a", hypothesis="x", confidence=0.9)]
    with pytest.raises(ValueError, match=str(index)):
        weighted_consensus(claims, {index: Verdict.REFUTED})
