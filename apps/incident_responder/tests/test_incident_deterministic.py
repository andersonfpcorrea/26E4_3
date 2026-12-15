from math import nan

import pytest
from conftest import reply_of, run_actor
from incident_responder.deterministic import (
    ANALYSTS,
    briefing,
    closing,
    collector,
    consensus,
    consensus_accepts,
    decision,
    escalation,
    intake,
    monitor,
    reinvestigation,
)
from incident_responder.scenarios import ALARM_AT
from langgraph.checkpoint.memory import InMemorySaver
from primitives.composition import compile_root, sequence
from primitives.gateway import CallResult
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, TextPart, data_of, new_message
from primitives.state import checkpoint_serde

CANONICAL = [
    {"actor": "events-analyst", "hypothesis": "bad-deploy", "confidence": 0.9},
    {"actor": "change-analyst", "hypothesis": "bad-deploy", "confidence": 0.8},
    {"actor": "metrics-analyst", "hypothesis": "ddb-throttle", "confidence": 0.6},
]


def frozen() -> float:
    return 0.0


KNOWN_INTAKE = {"intake.slo": "checkout-availability", "intake.known": True}


def text_of(message) -> str:
    return "\n".join(p.text for p in message.parts if isinstance(p, TextPart))


def without_history(out):
    history = out.pop("history")
    assert history[-1] == {key: out[key] for key in ("decided", "cause", "score", "scores", "rule")}
    return out


def test_consensus_on_canonical_causes():
    out = without_history(
        run_actor(
            consensus(weights={}),
            {"verdicts": [{"index": 2, "verdict": "refuted"}]},
            facts={"collector.claims": CANONICAL},
        )
    )
    assert out == {
        "decided": True,
        "cause": "bad-deploy",
        "score": pytest.approx(1.0),
        "scores": out["scores"],
        "rule": "decided",
        "challenges": [
            {"index": 2, "actor": "metrics-analyst", "cause": "ddb-throttle", "verdict": "refuted"}
        ],
    }
    assert out["scores"]["ddb-throttle"] == 0.0


def test_consensus_ignores_claims_in_the_skeptic_reply():
    injected = [{"actor": "skeptic", "hypothesis": "capacity", "confidence": 1.0}]
    out = run_actor(
        consensus(weights={}),
        {"claims": injected, "verdicts": []},
        facts={"collector.claims": CANONICAL[:1]},
    )
    assert out["cause"] == "bad-deploy" and "capacity" not in out["scores"]


def test_consensus_applies_weights_and_limits():
    out = run_actor(
        consensus(weights={"metrics-analyst": 10.0}, threshold=0.6, margin=0.2),
        {"verdicts": []},
        facts={"collector.claims": CANONICAL},
    )
    assert out["decided"] is True and out["cause"] == "ddb-throttle"
    strict = run_actor(
        consensus(weights={}, threshold=0.99),
        {"verdicts": []},
        facts={"collector.claims": CANONICAL},
    )
    assert strict["decided"] is False and strict["rule"] == "below-threshold"


def test_consensus_keeps_verdict_indices_on_malformed_claims():
    claims = [{"actor": "x", "hypothesis": "capacity", "confidence": nan}, *CANONICAL]
    out = run_actor(
        consensus(weights={}),
        {"verdicts": [{"index": 1, "verdict": "refuted"}, {"index": 2, "verdict": "refuted"}]},
        facts={"collector.claims": claims},
    )
    assert out["cause"] == "ddb-throttle" and out["scores"]["bad-deploy"] == 0.0
    assert [c["index"] for c in out["challenges"]] == [1, 2]


def test_consensus_all_refuted_has_no_support():
    verdicts = [{"index": i, "verdict": "refuted"} for i in range(3)]
    out = without_history(
        run_actor(
            consensus(weights={}), {"verdicts": verdicts}, facts={"collector.claims": CANONICAL}
        )
    )
    assert out == {
        "decided": False,
        "cause": None,
        "score": 0.0,
        "scores": {"bad-deploy": 0.0, "ddb-throttle": 0.0},
        "rule": "no-support",
        "challenges": [
            {"index": i, "actor": c["actor"], "cause": c["hypothesis"], "verdict": "refuted"}
            for i, c in enumerate(CANONICAL)
        ],
    }


def test_consensus_tie_is_undecided():
    tie = [
        {"actor": "metrics-analyst", "hypothesis": "capacity", "confidence": 0.5},
        {"actor": "events-analyst", "hypothesis": "bad-deploy", "confidence": 0.5},
    ]
    facts = {"collector.claims": tie}
    out = run_actor(consensus(weights={}), {"verdicts": []}, facts=facts)
    assert out["decided"] is False and out["rule"] == "below-threshold"
    assert out["score"] == pytest.approx(0.5)
    lenient = run_actor(consensus(weights={}, threshold=0.5), {"verdicts": []}, facts=facts)
    assert lenient["decided"] is False and lenient["rule"] == "insufficient-margin"


@pytest.mark.parametrize("facts", [{}, {"collector.claims": "x"}, {"collector.claims": [1]}])
def test_consensus_without_claims_is_undecided(facts):
    out = without_history(run_actor(consensus(weights={}), {"verdicts": "nope"}, facts=facts))
    assert out == {
        "decided": False,
        "cause": None,
        "score": 0.0,
        "scores": {},
        "rule": "no-claims",
        "challenges": [],
    }


def test_collector_keeps_analyst_order():
    results = [
        {"claims": [{"cause": "capacity", "confidence": 0.4}]},
        {"claims": [{"cause": "bad-deploy", "confidence": 0.7, "evidence": ["v42 at 1740"]}]},
        {"claims": [{"cause": "bad-deploy", "confidence": 0.9}]},
    ]
    reply = reply_of(collector(), {"results": results, "texts": ["", "", ""]})
    claims = reply.parts[-1].data["claims"]
    assert [(c["actor"], c["hypothesis"]) for c in claims] == [
        ("metrics-analyst", "capacity"),
        ("change-analyst", "bad-deploy"),
        ("events-analyst", "bad-deploy"),
    ]
    assert claims[1] == {
        "actor": "change-analyst",
        "hypothesis": "bad-deploy",
        "confidence": 0.7,
        "evidence": ["v42 at 1740"],
    }
    text = text_of(reply)
    assert "0. metrics-analyst: capacity (confidence 0.40)" in text
    assert "2. events-analyst: bad-deploy (confidence 0.90)" in text
    assert ANALYSTS == ("metrics-analyst", "change-analyst", "events-analyst")


def test_collector_drops_malformed_results():
    results = ["x", {"claims": [{"cause": "made-up", "confidence": 0.9}]}, {"claims": None}]
    assert run_actor(collector(), {"results": results}) == {
        "claims": [],
        "unattributed": 0,
        "unparsed": list(ANALYSTS),
    }
    assert run_actor(collector(), {"results": "x"}) == {
        "claims": [],
        "unattributed": 0,
        "unparsed": [],
    }


def test_collector_counts_unattributed_results():
    extra = {"claims": [{"cause": "capacity", "confidence": 1.0}]}
    results = [{}, {}, {"claims": [{"cause": "bad-deploy", "confidence": 0.9}]}, extra, extra]
    out = run_actor(collector(), {"results": results})
    assert [c["actor"] for c in out["claims"]] == ["events-analyst"]
    assert out["unattributed"] == 2
    assert out["unparsed"] == ["metrics-analyst", "change-analyst"]


def test_collector_gathers_analyst_facts_without_results():
    facts = {
        "events-analyst.claims": [{"cause": "bad-deploy", "confidence": 0.9}],
        "metrics-analyst.claims": [{"cause": "capacity", "confidence": 0.4}],
        "change-analyst.claims": "garbage",
        "skeptic.claims": [{"cause": "unknown", "confidence": 1.0}],
    }
    reply = reply_of(collector(), {"text": "review the claims"}, facts=facts)
    claims = reply.parts[-1].data["claims"]
    assert [(c["actor"], c["hypothesis"]) for c in claims] == [
        ("metrics-analyst", "capacity"),
        ("events-analyst", "bad-deploy"),
    ]
    assert reply.parts[-1].data["unparsed"] == ["change-analyst"]
    assert "1. events-analyst: bad-deploy (confidence 0.90)" in text_of(reply)


def test_collector_prefers_join_results_over_facts():
    facts = {"metrics-analyst.claims": [{"cause": "capacity", "confidence": 0.4}]}
    results = [{"claims": [{"cause": "bad-deploy", "confidence": 0.7}]}]
    out = run_actor(collector(), {"results": results}, facts=facts)
    assert [c["hypothesis"] for c in out["claims"]] == ["bad-deploy"]
    assert out["unparsed"] == []


def test_an_analyst_reporting_no_claims_is_parsed():
    out = run_actor(collector(), {"results": [{"claims": []}]})
    assert out["unparsed"] == []


def test_collector_without_any_source_has_no_claims():
    reply = reply_of(collector(), {})
    assert reply.parts[-1].data == {"claims": [], "unattributed": 0, "unparsed": []}
    assert text_of(reply) == "No claims to judge."


def test_collector_claims_reach_consensus_through_facts():
    root = sequence("investigation", [collector(), consensus(weights={})])
    graph = compile_root(root, InMemorySaver(serde=checkpoint_serde()))
    request = new_message(
        task_id="t",
        sender="boss",
        recipient="investigation",
        act=Act.REQUEST,
        parts=[
            DataPart(data={"results": [{"claims": [{"cause": "bad-deploy", "confidence": 1}]}]})
        ],
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request], "facts": {}}, {"configurable": {"thread_id": "t"}}
    )
    assert final["facts"]["collector.claims"][0]["actor"] == "metrics-analyst"
    assert final["facts"]["consensus.cause"] == "bad-deploy"


def record_ok(ledger, capability, call_id="c1", task_id="t"):
    """Record in the Ledger an effect outcome of capability that ran fine."""
    ledger.append(
        task_id,
        EntryKind.EFFECT_OUTCOME,
        {"call_id": call_id, "capability": capability, "result": {"status": "ok", "value": {}}},
        dedupe_key=f"outcome:{call_id}",
    )


def test_monitor_without_action(gateway):
    out = run_actor(
        monitor(clock=frozen), {"action": None, "at": 0}, facts=KNOWN_INTAKE, gateway=gateway
    )
    assert out == {"verified": None, "burn_rate_5m": None, "reason": "no-action"}


@pytest.mark.parametrize("action", [None, "", 5, ["rollback"], {}])
def test_monitor_treats_non_text_actions_as_none(gateway, action):
    out = run_actor(monitor(clock=frozen), {"action": action}, facts=KNOWN_INTAKE, gateway=gateway)
    assert out == {"verified": None, "burn_rate_5m": None, "reason": "no-action"}


def test_monitor_verifies_after_rollback(registry, gateway, clock, ledger):
    clock.now = ALARM_AT
    rollback = registry.get("rollback")
    rollback.handler(rollback.input_model(service="orders"))
    record_ok(ledger, "rollback")
    out = run_actor(
        monitor(clock=clock), {"action": "rollback"}, facts=KNOWN_INTAKE, gateway=gateway
    )
    assert out["verified"] is True and out["burn_rate_5m"] < 6 and out["reason"] is None


def test_monitor_reports_a_failed_remediation(gateway, clock, ledger):
    clock.now = ALARM_AT
    record_ok(ledger, "set_flag")
    out = run_actor(
        monitor(clock=clock), {"action": "set_flag"}, facts=KNOWN_INTAKE, gateway=gateway
    )
    assert out["verified"] is False and out["burn_rate_5m"] >= 6
    calls = [e for e in ledger.read("t") if e.kind is EntryKind.EFFECT_OUTCOME]
    assert len(calls) == 1


@pytest.mark.parametrize("claimed", [None, "", "set_flag"])
def test_monitor_verifies_a_recorded_remediation_whatever_the_self_report(
    gateway, clock, ledger, claimed
):
    clock.now = ALARM_AT
    record_ok(ledger, "rollback")
    out = run_actor(monitor(clock=clock), {"action": claimed}, facts=KNOWN_INTAKE, gateway=gateway)
    assert out["verified"] is False and out["burn_rate_5m"] >= 6
    assert out["reason"] == f"self-report {claimed or 'none'} vs recorded rollback"


def test_monitor_does_not_verify_a_self_reported_action_the_ledger_lacks(gateway, ledger):
    out = run_actor(
        monitor(clock=frozen), {"action": "rollback"}, facts=KNOWN_INTAKE, gateway=gateway
    )
    assert out == {
        "verified": None,
        "burn_rate_5m": None,
        "reason": "no-action; self-report rollback vs recorded none",
    }
    assert not [e for e in ledger.read("t") if e.payload.get("capability") == "verify"]


@pytest.mark.parametrize("capability", ["ingest_document", "set_autonomy"])
def test_monitor_ignores_effects_that_are_not_remediations(gateway, ledger, capability):
    record_ok(ledger, capability)
    out = run_actor(monitor(clock=frozen), {"action": None}, facts=KNOWN_INTAKE, gateway=gateway)
    assert out == {"verified": None, "burn_rate_5m": None, "reason": "no-action"}


def test_monitor_ignores_remediations_that_did_not_run(gateway, ledger):
    ledger.append(
        "t",
        EntryKind.EFFECT_OUTCOME,
        {"call_id": "c1", "capability": "rollback", "result": {"status": "denied"}},
        dedupe_key="outcome:c1",
    )
    out = run_actor(monitor(clock=frozen), {"action": None}, facts=KNOWN_INTAKE, gateway=gateway)
    assert out["reason"] == "no-action"


@pytest.mark.parametrize(
    "facts",
    [{}, {"intake.slo": "checkout-availability", "intake.known": False}, {"intake.slo": 3}],
)
def test_monitor_without_a_known_slo(gateway, ledger, facts):
    record_ok(ledger, "rollback")
    out = run_actor(monitor(clock=frozen), {"action": "rollback"}, facts=facts, gateway=gateway)
    assert out == {"verified": None, "burn_rate_5m": None, "reason": "unknown-slo"}


def test_monitor_without_gateway_reports_refusal():
    out = run_actor(monitor(clock=frozen), {"action": "rollback"}, facts=KNOWN_INTAKE)
    assert out == {"verified": None, "burn_rate_5m": None, "reason": "refused"}


def test_intake_reads_budget_status(slos, gateway, clock):
    clock.now = ALARM_AT
    out = run_actor(
        intake(slos=slos, clock=clock), {"slo": "checkout-availability"}, gateway=gateway
    )
    assert out == {
        "slo": "checkout-availability",
        "known": True,
        "service": "orders",
        "evidence": "available",
        "reason": None,
        "fast_burn": True,
        "slow_burn": out["slow_burn"],
        "budget_remaining": out["budget_remaining"],
        "alarm_at": ALARM_AT,
    }
    assert isinstance(out["slow_burn"], bool) and 0 <= out["budget_remaining"] <= 1


@pytest.mark.parametrize(
    ("data", "slo"),
    [({"slo": "nope"}, "nope"), ({}, None), ({"slo": 7}, None), ({"slo": ["x"]}, None)],
)
def test_intake_marks_unknown_slos(slos, gateway, data, slo):
    assert run_actor(intake(slos=slos, clock=frozen), data, gateway=gateway) == {
        "slo": slo,
        "known": False,
        "reason": "unknown-slo",
    }


UNAVAILABLE = {
    "slo": "checkout-availability",
    "known": True,
    "service": "orders",
    "evidence": "unavailable",
    "fast_burn": None,
    "slow_burn": None,
    "budget_remaining": None,
    "alarm_at": 0.0,
}


def test_intake_keeps_a_known_slo_when_budget_status_fails(slos):
    out = run_actor(intake(slos=slos, clock=frozen), {"slo": "checkout-availability"})
    assert out == {**UNAVAILABLE, "reason": "budget-status-refused"}


class FixedGateway:
    def __init__(self, result):
        self.result = result

    def call(self, **kwargs):
        return self.result


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (CallResult(status="ok", value={"refused": "unknown-slo"}), "unknown-slo"),
        (CallResult(status="ok", value=["not", "a", "status"]), "budget-status-malformed"),
        (CallResult(status="error", detail="boom"), "budget-status-error"),
    ],
)
def test_intake_reports_why_budget_evidence_is_unavailable(slos, result, reason):
    out = run_actor(
        intake(slos=slos, clock=frozen),
        {"slo": "checkout-availability"},
        gateway=FixedGateway(result),
    )
    assert out == {**UNAVAILABLE, "reason": reason}


def test_intake_declares_budget_status(slos):
    assert intake(slos=slos, clock=frozen).capabilities == ("budget_status",)
    assert monitor(clock=frozen).capabilities == ("verify", "list_actions")


DECIDED_FACTS = {
    "intake.slo": "checkout-availability",
    "intake.service": "orders",
    "consensus.decided": True,
    "consensus.cause": "bad-deploy",
    "consensus.score": 0.8123,
}


def test_briefing_builds_the_remediator_request_from_facts():
    reply = reply_of(briefing(), {"cause": "capacity", "decided": True}, facts=DECIDED_FACTS)
    assert reply.parts[-1].data == {
        "service": "orders",
        "slo": "checkout-availability",
        "decided": True,
        "cause": "bad-deploy",
        "score": 0.8123,
        "evidence": None,
    }
    assert text_of(reply) == "Decided cause: bad-deploy (score 0.81)"


def test_briefing_flags_unavailable_evidence():
    facts = {**DECIDED_FACTS, "intake.evidence": "unavailable"}
    reply = reply_of(briefing(), {}, facts=facts)
    assert reply.parts[-1].data["evidence"] == "unavailable"
    assert text_of(reply) == "Decided cause: bad-deploy (score 0.81); SLO evidence unavailable"


def test_briefing_never_reports_no_incident_without_evidence():
    facts = {**DECIDED_FACTS, "consensus.cause": "no-incident", "intake.evidence": "unavailable"}
    reply = reply_of(briefing(), {}, facts=facts)
    assert reply.parts[-1].data["decided"] is False
    assert text_of(reply) == (
        "SLO evidence unavailable: an incident cannot be confirmed or ruled out; take no action"
    )


@pytest.mark.parametrize(
    "facts",
    [
        {**DECIDED_FACTS, "consensus.decided": False},
        {**DECIDED_FACTS, "consensus.decided": "yes"},
        {**DECIDED_FACTS, "consensus.cause": None},
        {},
    ],
)
def test_briefing_without_a_decision_takes_no_action(facts):
    reply = reply_of(briefing(), {}, facts=facts)
    assert reply.parts[-1].data["decided"] is False
    assert text_of(reply) == "No decided cause: take no action"


def test_closing_builds_the_audit_request():
    facts = {
        **DECIDED_FACTS,
        "remediator.action": "rollback",
        "remediator.service": "orders",
        "remediator.rationale": "rollback runbook: roll back the bad deploy",
        "monitor.verified": True,
    }
    reply = reply_of(closing(), {"anything": 1}, facts=facts)
    assert reply.act is Act.RESULT
    assert reply.parts[-1].data == {
        "task_id": "t",
        "alarm_slo": "checkout-availability",
        "decided": True,
        "cause": "bad-deploy",
        "score": 0.8123,
        "action": "rollback",
        "service": "orders",
        "action_service": "orders",
        "rationale": "rollback runbook: roll back the bad deploy",
        "verified": True,
        "actions": None,
        "unparsed": [],
    }
    assert text_of(reply) == (
        "Incident t on checkout-availability: decided cause bad-deploy (score 0.81); "
        "remediator reports rollback on orders; verified True\nLedger actions: unavailable"
    )


SINGLE_FACTS = {
    "intake.slo": "checkout-availability",
    "intake.service": "orders",
    "commander.cause": "bad-deploy",
    "commander.confidence": 0.85,
    "commander.action": "rollback",
    "commander.service": "orders",
    "commander.rationale": "rollback runbook: roll back the bad deploy",
}


def test_closing_takes_decision_and_self_report_from_the_single_commander():
    reply = reply_of(closing(), {}, facts=SINGLE_FACTS)
    data = reply.parts[-1].data
    assert (data["decided"], data["cause"], data["score"]) == (True, "bad-deploy", 0.85)
    assert (data["action"], data["action_service"], data["rationale"]) == (
        "rollback",
        "orders",
        "rollback runbook: roll back the bad deploy",
    )
    assert "decided cause bad-deploy (score 0.85)" in text_of(reply)
    assert "commander reports rollback on orders" in text_of(reply)


@pytest.mark.parametrize(
    "change",
    [
        {"commander.confidence": 0.59},
        {"commander.confidence": True},
        {"commander.confidence": 1.5},
        {"commander.confidence": "0.9"},
        {"commander.cause": "no-incident"},
        {"commander.cause": "unknown"},
        {"commander.cause": "aliens"},
    ],
)
def test_closing_single_commander_decides_only_a_confident_canonical_cause(change):
    data = reply_of(closing(), {}, facts={**SINGLE_FACTS, **change}).parts[-1].data
    assert data["decided"] is False


def test_closing_single_commander_without_confidence_scores_zero():
    facts = {k: v for k, v in SINGLE_FACTS.items() if k != "commander.confidence"}
    data = reply_of(closing(), {}, facts=facts).parts[-1].data
    assert data["decided"] is False and data["score"] == 0.0


def test_closing_flat_run_without_remediation_reports_no_action():
    facts = {
        **DECIDED_FACTS,
        "commander.action": "rollback",
        "commander.service": "orders",
        "commander.result": {"cause": "bad-deploy"},
    }
    reply = reply_of(closing(), {}, facts=facts)
    data = reply.parts[-1].data
    assert data["action"] is None and data["action_service"] is None
    assert (data["decided"], data["cause"]) == (True, "bad-deploy")
    assert "remediator reports no action" in text_of(reply)
    assert "commander reports" not in text_of(reply)


def test_closing_lists_the_ledger_actions(gateway, ledger):
    decision = {
        "capability": "rollback",
        "outcome": "allow",
        "assessment": None,
        "rule": "profile:bold:high",
    }
    ledger.append(
        "t",
        EntryKind.POLICY,
        {"call_id": "c1", "decision": decision},
        dedupe_key="policy:c1",
    )
    ledger.append(
        "t",
        EntryKind.EFFECT_INTENT,
        {
            "call_id": "c1",
            "actor": "remediator",
            "capability": "rollback",
            "args": {"service": "orders"},
        },
        dedupe_key="effect:c1",
    )
    ledger.append(
        "t",
        EntryKind.EFFECT_OUTCOME,
        {
            "call_id": "c1",
            "capability": "rollback",
            "result": {"status": "ok", "value": {}, "decision": decision, "detail": None},
        },
        dedupe_key="outcome:c1",
    )
    reply = reply_of(closing(), {}, facts=DECIDED_FACTS, gateway=gateway)
    assert reply.parts[-1].data["actions"] == [
        {
            "capability": "rollback",
            "service": "orders",
            "status": "ok",
            "decision": {"outcome": "allow", "rule": "profile:bold:high"},
            "detail": None,
        }
    ]
    assert text_of(reply).endswith("Ledger actions: rollback ok orders")


def test_closing_declares_list_actions():
    assert closing().capabilities == ("list_actions",)


def test_closing_tolerates_malformed_facts():
    facts = {"remediator.action": 5, "monitor.verified": "yes", "consensus.score": nan}
    out = run_actor(closing(), {}, facts=facts)
    assert out == {
        "task_id": "t",
        "alarm_slo": None,
        "decided": False,
        "cause": None,
        "score": 0.0,
        "action": None,
        "service": None,
        "action_service": None,
        "rationale": None,
        "verified": None,
        "actions": None,
        "unparsed": [],
    }


def test_closing_names_the_analysts_whose_answers_did_not_parse():
    facts = {**DECIDED_FACTS, "collector.unparsed": ["metrics-analyst", 3, "events-analyst"]}
    reply = reply_of(closing(), {}, facts=facts)
    assert reply.parts[-1].data["unparsed"] == ["metrics-analyst", "events-analyst"]
    assert text_of(reply).endswith(
        "\nAnalysts without valid claims: metrics-analyst, events-analyst"
    )


def escalated(facts, *, gateway=None, approver="on-call"):
    """Run escalation on a trigger and return its messages: the notice and the result."""
    graph = compile_root(
        escalation(approver=approver), InMemorySaver(serde=checkpoint_serde()), gateway=gateway
    )
    request = new_message(
        task_id="t", sender="boss", recipient="escalation", act=Act.REQUEST, parts=[]
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request], "facts": dict(facts)},
        {"configurable": {"thread_id": "t"}},
    )
    return [m for m in final["inbox"] if m.sender == "escalation"]


def notice_of(messages, approver="on-call"):
    notices = [m for m in messages if m.act is Act.INFORM and m.recipient == approver]
    assert len(notices) == 1
    return notices[0]


RESOLVED_FACTS = {
    "intake.evidence": "available",
    "closing.decided": True,
    "closing.cause": "bad-deploy",
    "consensus.scores": {"bad-deploy": 0.81},
    "monitor.verified": True,
    "reporter.postmortem_id": "agent/postmortem-t",
}


def test_escalation_tells_on_call_a_verified_remediation_resolved_it(gateway, ledger):
    record_ok(ledger, "rollback")
    record_ok(ledger, "ingest_document", call_id="c2")
    messages = escalated(RESOLVED_FACTS, gateway=gateway)
    notice = notice_of(messages)
    assert notice.parts[-1].data == {
        "outcome": "resolved",
        "reasons": [],
        "cause": "bad-deploy",
        "scores": {"bad-deploy": 0.81},
        "action": "rollback",
        "verified": True,
        "postmortem_id": "agent/postmortem-t",
    }
    assert text_of(notice) == "Incident t resolved: bad-deploy, rollback verified True"
    results = [m for m in messages if m.act is Act.RESULT]
    assert [r.recipient for r in results] == ["boss"]
    assert results[0].parts[-1].data == notice.parts[-1].data


def test_escalation_tells_on_call_there_was_nothing_to_do(gateway, ledger):
    record_ok(ledger, "ingest_document")
    facts = {
        "intake.evidence": "available",
        "closing.decided": True,
        "closing.cause": "no-incident",
        "reporter.postmortem_id": "agent/postmortem-t",
    }
    data = notice_of(escalated(facts, gateway=gateway)).parts[-1].data
    assert (data["outcome"], data["reasons"], data["action"]) == ("nothing-to-do", [], None)
    assert data["scores"] == {} and data["verified"] is None


def rejected(ledger, capability="rollback"):
    ledger.append(
        "t",
        EntryKind.EFFECT_OUTCOME,
        {"call_id": "c9", "capability": capability, "result": {"status": "rejected"}},
        dedupe_key="outcome:c9",
    )


def denied(ledger, capability="set_flag", rule="guardrail:no-decision"):
    decision = {"capability": capability, "outcome": "deny", "assessment": None, "rule": rule}
    ledger.append(
        "t", EntryKind.POLICY, {"call_id": "c8", "decision": decision}, dedupe_key="policy:c8"
    )


@pytest.mark.parametrize(
    "change,record,reason",
    [
        ({"closing.decided": False}, None, "undecided"),
        ({"closing.cause": "unknown"}, None, "undecided"),
        ({"monitor.verified": False}, record_ok, "verification-failed"),
        ({"intake.evidence": "unavailable"}, record_ok, "evidence-unavailable"),
        ({}, None, "no-remediation"),
        ({}, rejected, "rejected rollback"),
        ({}, denied, "denied set_flag (guardrail:no-decision)"),
        ({"closing.unparsed": ["events-analyst"]}, record_ok, "unparsed events-analyst"),
        (
            {"monitor.verified": None, "monitor.reason": "refused"},
            record_ok,
            "verification-unavailable",
        ),
    ],
)
def test_escalation_hands_the_incident_to_on_call(gateway, ledger, change, record, reason):
    if record is record_ok:
        record_ok(ledger, "rollback")
    elif record is not None:
        record(ledger)
    data = notice_of(escalated({**RESOLVED_FACTS, **change}, gateway=gateway)).parts[-1].data
    assert data["outcome"] == "escalate" and reason in data["reasons"]


def test_escalation_without_the_ledger_record_escalates():
    data = notice_of(escalated(RESOLVED_FACTS)).parts[-1].data
    assert data["outcome"] == "escalate" and "actions-unavailable" in data["reasons"]


def test_escalation_addresses_the_configured_approver(gateway, ledger):
    record_ok(ledger, "rollback")
    notice = notice_of(escalated(RESOLVED_FACTS, gateway=gateway, approver="sre"), "sre")
    assert "Incident t resolved" in text_of(notice)


def test_escalation_text_names_the_reasons(gateway):
    notice = notice_of(escalated({"closing.decided": False}, gateway=gateway))
    assert text_of(notice).startswith("Incident t needs on-call: undecided")


def test_escalation_declares_list_actions():
    assert escalation(approver="on-call").capabilities == ("list_actions",)


GARBAGE = [{}, {"results": [None, 3]}, {"verdicts": {"index": 0}}, {"action": [1]}, {"slo": {}}]


@pytest.mark.parametrize("data", GARBAGE)
def test_every_actor_is_total(slos, data):
    garbage_facts = {
        "collector.claims": [None, {"actor": 1}],
        "intake.slo": None,
        "consensus.cause": 4,
        "consensus.score": "high",
    }
    actors = [
        intake(slos=slos, clock=frozen),
        collector(),
        consensus(weights={}),
        monitor(clock=frozen),
        briefing(),
        closing(),
    ]
    for actor in actors:
        reply = reply_of(actor, data, facts=garbage_facts)
        assert reply.act is Act.RESULT and reply.recipient == "boss"


def feedback(data, act=Act.RESULT):
    return new_message(
        task_id="t",
        sender="consensus",
        recipient="deliberation",
        act=act,
        parts=[DataPart(data=data)],
    )


def challenge(index, cause, verdict="refuted", actor="change-analyst"):
    return {"index": index, "actor": actor, "cause": cause, "verdict": verdict}


def test_consensus_lists_contested_and_refuted_claims_as_challenges():
    out = run_actor(
        consensus(weights={}),
        {"verdicts": [{"index": 0, "verdict": "contested"}, {"index": 1, "verdict": "supported"}]},
        facts={"collector.claims": CANONICAL},
    )
    assert out["challenges"] == [challenge(0, "bad-deploy", "contested", "events-analyst")]


def test_consensus_accepts_a_decision_whose_leading_cause_stands_unchallenged():
    decided = {"decided": True, "cause": "bad-deploy", "rule": "decided"}
    assert consensus_accepts(feedback({**decided, "challenges": []}))
    assert consensus_accepts(feedback({**decided, "challenges": [challenge(2, "ddb-throttle")]}))


@pytest.mark.parametrize(
    "data",
    [
        {"decided": False, "cause": "bad-deploy", "rule": "below-threshold", "challenges": []},
        {"decided": True, "cause": "bad-deploy", "challenges": [challenge(0, "bad-deploy")]},
        {
            "decided": True,
            "cause": "bad-deploy",
            "challenges": [challenge(0, "bad-deploy", "contested")],
        },
        {"decided": True, "cause": None, "challenges": []},
        {"decided": "yes", "cause": "bad-deploy", "challenges": []},
        {"decided": True, "cause": "bad-deploy", "challenges": "none"},
        {"error": "watchdog-exhausted"},
    ],
)
def test_consensus_rejects_undecided_challenged_or_malformed_feedback(data):
    assert not consensus_accepts(feedback(data))


def test_consensus_rejects_an_error_even_when_it_looks_decided():
    data = {"decided": True, "cause": "bad-deploy", "challenges": []}
    assert not consensus_accepts(feedback(data, Act.ERROR))


def test_reinvestigation_keeps_the_request_and_names_the_challenges():
    request = new_message(
        task_id="t",
        sender="commander",
        recipient="investigation",
        act=Act.REQUEST,
        parts=[TextPart(text='{"slo": "checkout-availability"}')],
    )
    rejected = feedback(
        {
            "decided": True,
            "cause": "bad-deploy",
            "rule": "decided",
            "challenges": [challenge(1, "bad-deploy"), "junk"],
        }
    )
    parts = reinvestigation(request, rejected)
    assert parts[0] == request.parts[0]
    assert "change-analyst: bad-deploy refuted" in parts[1].text
    assert parts[2].data == {
        "previous": {"decided": True, "cause": "bad-deploy", "rule": "decided"},
        "challenges": [challenge(1, "bad-deploy")],
    }


def test_reinvestigation_without_challenges_asks_for_a_decision():
    request = new_message(
        task_id="t", sender="commander", recipient="investigation", act=Act.REQUEST
    )
    parts = reinvestigation(request, feedback({"decided": False, "rule": "below-threshold"}))
    assert "no cause was decided (below-threshold)" in parts[0].text
    assert parts[1].data["challenges"] == []


def test_decision_answers_the_consensus_facts_with_the_rounds_taken():
    facts = {
        "consensus.decided": True,
        "consensus.cause": "bad-deploy",
        "consensus.score": 0.9,
        "consensus.scores": {"bad-deploy": 0.9, "capacity": 0.1},
        "consensus.rule": "decided",
    }
    reply = reply_of(decision(), {"claims": [], "rounds": 2}, facts=facts)
    assert data_of(reply) == {
        "decided": True,
        "cause": "bad-deploy",
        "score": 0.9,
        "scores": {"bad-deploy": 0.9, "capacity": 0.1},
        "rule": "decided",
        "rounds": 2,
        "round": 2,
        "contested": False,
    }
    assert text_of(reply) == "Decided cause bad-deploy (score 0.90) after 2 rounds"


def round_result(decided, cause, score, rule):
    return {"decided": decided, "cause": cause, "score": score, "scores": {}, "rule": rule}


def test_decision_falls_back_to_the_best_decided_round_marked_contested():
    history = [
        round_result(True, "capacity", 0.7, "decided"),
        round_result(True, "bad-deploy", 0.8, "decided"),
        round_result(True, "capacity", 0.75, "decided"),
        round_result(False, "bad-deploy", 0.5, "below-threshold"),
    ]
    facts = {
        "consensus.decided": False,
        "consensus.cause": "bad-deploy",
        "consensus.score": 0.5,
        "consensus.scores": {},
        "consensus.rule": "below-threshold",
        "consensus.history": history,
    }
    reply = reply_of(decision(), {"rounds": 3}, facts=facts)
    assert data_of(reply) == {
        "decided": True,
        "cause": "bad-deploy",
        "score": 0.8,
        "scores": {},
        "rule": "decided",
        "rounds": 3,
        "round": 1,
        "contested": True,
    }
    assert text_of(reply) == (
        "Decided cause bad-deploy (score 0.80) in round 1, contested in a later round, "
        "after 3 rounds"
    )


def test_decision_ignores_rounds_outside_this_loop():
    history = [round_result(True, "capacity", 0.9, "decided")] + [
        round_result(False, None, 0.0, "no-claims")
    ] * 2
    facts = {
        "consensus.decided": False,
        "consensus.rule": "no-claims",
        "consensus.history": history,
    }
    out = run_actor(decision(), {"rounds": 2}, facts=facts)
    assert out["decided"] is False and out["contested"] is False and out["round"] == 2


def test_consensus_keeps_the_history_of_its_rounds():
    first = run_actor(
        consensus(weights={}), {"verdicts": []}, facts={"collector.claims": CANONICAL}
    )
    second = run_actor(
        consensus(weights={}),
        {"verdicts": []},
        facts={"collector.claims": CANONICAL[2:], "consensus.history": first["history"]},
    )
    assert [entry["cause"] for entry in second["history"]] == ["bad-deploy", "ddb-throttle"]
    assert second["history"][0] == {
        key: first[key] for key in ("decided", "cause", "score", "scores", "rule")
    }


def test_decision_without_consensus_is_undecided():
    reply = reply_of(decision(), {"rounds": "two"})
    assert data_of(reply) == {
        "decided": False,
        "cause": None,
        "score": 0.0,
        "scores": {},
        "rule": None,
        "rounds": None,
        "round": None,
        "contested": False,
    }
    assert text_of(reply) == "No decided cause"


def test_decision_numbers_rounds_from_the_end_when_some_round_left_no_consensus():
    history = [round_result(True, "capacity", 0.9, "decided"), round_result(False, None, 0.0, "x")]
    facts = {"consensus.decided": False, "consensus.history": history}
    out = run_actor(decision(), {"rounds": 3}, facts=facts)
    assert out["contested"] is True and out["round"] == 2 and out["cause"] == "capacity"
