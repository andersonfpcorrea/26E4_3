import pytest
from incident_responder.risk import ledger_risk_provider
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, new_message


def msg(sender, data, task_id="t"):
    return new_message(
        task_id=task_id,
        sender=sender,
        recipient="anyone",
        act=Act.INFORM,
        parts=(DataPart(data=data),),
    ).model_dump(mode="json")


def test_score_and_urgency_come_from_the_callers_facts(ledger, rollback):
    facts = {
        "intake.fast_burn": True,
        "intake.budget_remaining": 0.1,
        "consensus.decided": True,
        "consensus.cause": "bad-deploy",
        "consensus.score": 0.81,
    }
    context, urgency = ledger_risk_provider(ledger)("t", "remediator", rollback, facts)
    assert (
        context.backed is True
        and context.decision_score == 0.81
        and not context.succeeded_before
        and urgency.fast_burn
        and urgency.budget_remaining == 0.1
    )


def test_no_consensus_means_unknown_score(ledger, rollback):
    context, urgency = ledger_risk_provider(ledger)("t", "remediator", rollback, {})
    assert context.decision_score is None and context.backed is None
    assert not urgency.fast_burn and urgency.budget_remaining == 1.0


def test_ledgered_messages_of_the_task_are_not_score_or_urgency(ledger, rollback):
    ledger.append("t", EntryKind.MESSAGE, msg("consensus", {"score": 0.9}), dedupe_key="msg:a")
    ledger.append(
        "t",
        EntryKind.MESSAGE,
        msg("intake", {"fast_burn": True, "budget_remaining": 0.1}),
        dedupe_key="msg:b",
    )
    context, urgency = ledger_risk_provider(ledger)("t", "remediator", rollback, {})
    assert context.decision_score is None
    assert not urgency.fast_burn and urgency.budget_remaining == 1.0


def test_other_actors_facts_are_not_evidence(ledger, rollback):
    facts = {"commander.score": 0.95, "skeptic.score": 0.9, "monitor.fast_burn": True}
    context, urgency = ledger_risk_provider(ledger)("t", "remediator", rollback, facts)
    assert context.decision_score is None and not urgency.fast_burn


def test_track_record_requires_verified_success(ledger, rollback):
    ledger.append(
        "old",
        EntryKind.EFFECT_OUTCOME,
        {"capability": "rollback", "result": {"status": "ok"}},
        dedupe_key="outcome:x",
    )
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before
    verified(ledger, "old", "msg:c")
    assert ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def test_track_record_uses_recorded_result_shape_and_capability(ledger, rollback):
    ledger.append(
        "old",
        EntryKind.EFFECT_OUTCOME,
        {"call_id": "c", "capability": "set_flag", "result": {"status": "ok"}},
        dedupe_key="outcome:x",
    )
    verified(ledger, "old", "msg:c")
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before
    ledger.append(
        "old2",
        EntryKind.EFFECT_OUTCOME,
        {"call_id": "d", "capability": "rollback", "result": {"status": "error"}},
        dedupe_key="outcome:y",
    )
    verified(ledger, "old2", "msg:d")
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def test_verification_before_outcome_does_not_count(ledger, rollback):
    verified(ledger, "old", "msg:c")
    ledger.append(
        "old",
        EntryKind.EFFECT_OUTCOME,
        {"capability": "rollback", "result": {"status": "ok"}},
        dedupe_key="outcome:x",
    )
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def outcome(ledger, task, capability, key, status="ok"):
    ledger.append(
        task,
        EntryKind.EFFECT_OUTCOME,
        {"call_id": key, "capability": capability, "result": {"status": status}},
        dedupe_key=f"outcome:{key}",
    )


def verified(ledger, task, key, value=True, actor="monitor", human=False):
    ledger.append(
        task,
        EntryKind.CAPABILITY_CALL,
        {
            "call_id": f"{actor}:{key}:0",
            "actor": actor,
            "human": human,
            "capability": "verify",
            "args": {"slo": "checkout-availability", "since": 0.0},
            "result": {"status": "ok", "value": {"verified": value, "burn_rate_5m": 0.0}},
        },
        dedupe_key=f"call:{key}",
    )


def test_monitor_message_alone_is_not_a_verification(ledger, rollback):
    outcome(ledger, "old", "rollback", "a")
    ledger.append(
        "old", EntryKind.MESSAGE, msg("monitor", {"verified": True}, "old"), dedupe_key="msg:m"
    )
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


@pytest.mark.parametrize("actor", ["skeptic", "commander"])
def test_other_actors_verify_calls_are_not_credited(ledger, rollback, actor):
    outcome(ledger, "old", "rollback", "a")
    verified(ledger, "old", "v", actor=actor)
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def verify_args():
    return {"slo": "checkout-availability", "since": 0.0}


def test_a_human_verify_call_named_like_the_monitor_is_not_credited(gateway, ledger, rollback):
    outcome(ledger, "old", "rollback", "a")
    result = gateway.call_for_human(
        task_id="old", human="monitor", name="verify", args=verify_args(), call_id="monitor:x:0"
    )
    assert result.value["verified"] is True
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def test_a_task_named_monitor_still_credits_its_monitor(gateway, ledger, rollback):
    outcome(ledger, "monitor", "rollback", "a")
    gateway.call(
        task_id="monitor",
        actor="monitor",
        allowed=["verify"],
        name="verify",
        args=verify_args(),
        call_id="monitor:in:0",
    )
    assert ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


@pytest.mark.parametrize("bad", [1.5, -0.1, True, "0.9", None, [0.5], float("nan")])
def test_malformed_evidence_falls_back_to_safe_defaults(ledger, rollback, bad):
    facts = {"consensus.score": bad, "intake.fast_burn": "yes", "intake.budget_remaining": bad}
    context, urgency = ledger_risk_provider(ledger)("t", "remediator", rollback, facts)
    assert context.decision_score is None
    assert urgency.budget_remaining == 1.0 and not urgency.fast_burn


def test_verification_is_not_credited_across_a_later_outcome(ledger, rollback):
    outcome(ledger, "old", "rollback", "a")
    outcome(ledger, "old", "set_flag", "b")
    verified(ledger, "old", "msg:v")
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def test_failed_verification_then_second_remediation_does_not_credit_first(ledger, rollback):
    outcome(ledger, "old", "rollback", "a")
    verified(ledger, "old", "msg:v1", False)
    outcome(ledger, "old", "set_flag", "b")
    verified(ledger, "old", "msg:v2")
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before


def decided(cause, score=0.9, is_decided=True):
    return {"consensus.decided": is_decided, "consensus.cause": cause, "consensus.score": score}


@pytest.mark.parametrize(
    "cause,capability",
    [
        ("bad-deploy", "rollback"),
        ("bad-deploy", "deploy_freeze"),
        ("latency-flag", "set_flag"),
        ("ddb-throttle", "set_concurrency"),
        ("capacity", "set_concurrency"),
    ],
)
def test_a_decided_cause_backs_its_mitigations(ledger, registry, cause, capability):
    provide = ledger_risk_provider(ledger)
    context, _ = provide("t", "remediator", registry.get(capability), decided(cause, 0.8))
    assert context.backed is True and context.decision_score == 0.8


@pytest.mark.parametrize(
    "facts",
    [
        decided("no-incident"),
        decided("unknown"),
        decided("bad-deploy"),
        decided("latency-flag", is_decided=False),
        {"consensus.decided": True, "consensus.score": 0.9},
        {"consensus.rule": "no-claims"},
    ],
)
def test_a_mitigation_the_decision_does_not_back_has_no_score(ledger, registry, facts):
    context, _ = ledger_risk_provider(ledger)("t", "remediator", registry.get("set_flag"), facts)
    assert context.backed is False and context.decision_score is None


def test_non_mitigation_effects_are_outside_the_decision(ledger, registry):
    provide = ledger_risk_provider(ledger)
    context, _ = provide("t", "reporter", registry.get("ingest_document"), decided("no-incident"))
    assert context.backed is None and context.decision_score is None


@pytest.mark.parametrize("capability", ["rollback", "set_flag", "set_concurrency"])
def test_a_required_decision_not_yet_made_backs_no_mitigation(ledger, registry, capability):
    provide = ledger_risk_provider(ledger, decision_required=True)
    context, _ = provide("t", "remediator", registry.get(capability), {})
    assert context.backed is False and context.decision_score is None


def test_a_required_decision_leaves_other_effects_outside_it(ledger, registry):
    provide = ledger_risk_provider(ledger, decision_required=True)
    context, _ = provide("t", "reporter", registry.get("ingest_document"), {})
    assert context.backed is None


def test_a_required_decision_once_made_backs_its_mitigations(ledger, registry):
    provide = ledger_risk_provider(ledger, decision_required=True)
    context, _ = provide("t", "remediator", registry.get("set_flag"), decided("latency-flag"))
    assert context.backed is True and context.decision_score == 0.9


def test_reported_calls_never_count_as_verification(ledger, rollback):
    ledger.append(
        "old",
        EntryKind.EFFECT_OUTCOME,
        {"call_id": "c", "capability": "rollback", "result": {"status": "ok"}},
        dedupe_key="outcome:x",
    )
    ledger.append(
        "old",
        EntryKind.REPORTED_CALL,
        {
            "actor": "monitor",
            "origin": "remote",
            "human": False,
            "capability": "verify",
            "result": {"status": "ok", "value": {"verified": True}},
        },
        dedupe_key="reported:monitor:m:0",
    )
    assert not ledger_risk_provider(ledger)("t", "remediator", rollback, {})[0].succeeded_before
