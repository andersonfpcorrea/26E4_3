import json

import pytest
from conftest import reply_of
from incident_responder.capabilities import MAX_DOCUMENT_CHARACTERS, build_registry
from incident_responder.closers import auditor, remediator, reporter
from incident_responder.deterministic import closing
from incident_responder.prompts import AUDITOR, REPORTER
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from primitives.adapters.memory import InMemoryLedger
from primitives.adapters.scripted_model import ScriptedChatModel
from primitives.capabilities import CapabilityRegistry
from primitives.composition import compile_root, sequence
from primitives.gateway import Gateway
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, data_of, new_message
from primitives.policy import AutonomyProfile, Outcome
from primitives.risk import RiskLevel
from primitives.state import checkpoint_serde


def scripted(*responses: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(responses=list(responses) or [AIMessage(content="{}")])


def profile(outcome: Outcome) -> AutonomyProfile:
    return AutonomyProfile(
        name=f"all-{outcome.value}",
        outcomes={
            RiskLevel.LOW: outcome,
            RiskLevel.MEDIUM: outcome,
            RiskLevel.HIGH: outcome,
            RiskLevel.EXTREME: Outcome.DENY,
        },
    )


def call(registry, name, **kwargs):
    capability = registry.get(name)
    return capability.handler(capability.input_model(**kwargs))


def test_remediator_capabilities(registry):
    r = remediator(model=scripted(AIMessage(content="{}")), registry=registry)
    assert r.name == "remediator"
    assert set(r.capabilities) == {
        "search_knowledge",
        "deploy_freeze",
        "set_flag",
        "set_concurrency",
        "rollback",
    }


def test_auditor_has_no_capabilities():
    a = auditor(model=scripted(AIMessage(content="{}")))
    assert a.name == "auditor" and a.capabilities == ()


def test_reporter_only_ingests_documents(registry):
    r = reporter(model=scripted(AIMessage(content="{}")), registry=registry)
    assert r.name == "reporter" and r.capabilities == ("ingest_document",)


def test_reporter_prompt_asks_only_for_the_text():
    assert '"postmortem": "<the Markdown postmortem' in REPORTER
    assert "ingest_document" not in REPORTER and "postmortem_id" not in REPORTER
    assert '{"alarm", "closing", "verification", "audit"}' in REPORTER


def test_reporter_requires_ingest_document_in_the_registry():
    with pytest.raises(KeyError):
        reporter(model=scripted(), registry=CapabilityRegistry(()))


def test_reporter_stores_the_postmortem_under_the_task_id(registry, gateway, knowledge, ledger):
    draft = {
        "summary": "Rolled back b-42. Verified.",
        "postmortem": "# Summary\nRolled back b-42.",
        "id": "runbooks/rollback",
    }
    model = scripted(AIMessage(content=json.dumps(draft)))
    out = data_of(reply_of(reporter(model=model, registry=registry), {}, gateway=gateway))
    assert out == {"summary": "Rolled back b-42. Verified.", "postmortem_id": "agent/postmortem-t"}
    assert [p.document_id for p in knowledge.search("Rolled back b-42", 1)] == [
        "agent/postmortem-t"
    ]
    intents = [e.payload for e in ledger.read("t") if e.kind is EntryKind.EFFECT_INTENT]
    assert [(i["actor"], i["args"]["id"]) for i in intents] == [("reporter", "postmortem-t")]


def test_reporter_cuts_long_postmortems(registry, gateway, ledger):
    draft = {"summary": "s", "postmortem": "x" * (MAX_DOCUMENT_CHARACTERS + 10)}
    model = scripted(AIMessage(content=json.dumps(draft)))
    out = data_of(reply_of(reporter(model=model, registry=registry), {}, gateway=gateway))
    assert out["postmortem_id"] == "agent/postmortem-t"
    intent = next(e for e in ledger.read("t") if e.kind is EntryKind.EFFECT_INTENT)
    assert len(intent.payload["args"]["text"]) == MAX_DOCUMENT_CHARACTERS


@pytest.mark.parametrize("answer", ["not json", '{"summary": 3}', '{"postmortem": "  "}'])
def test_reporter_without_a_postmortem_stores_nothing(registry, gateway, ledger, answer):
    model = scripted(AIMessage(content=answer))
    out = data_of(reply_of(reporter(model=model, registry=registry), {}, gateway=gateway))
    assert out["postmortem_id"] is None
    assert not [e for e in ledger.read("t") if e.kind is EntryKind.EFFECT_INTENT]


def test_reporter_without_gateway_reports_no_postmortem(registry):
    model = scripted(AIMessage(content=json.dumps({"summary": "s", "postmortem": "p"})))
    out = data_of(reply_of(reporter(model=model, registry=registry), {}))
    assert out == {"summary": "s", "postmortem_id": None}


def test_list_actions_without_a_ledger_is_empty(registry):
    assert call(registry, "list_actions", task_id="t") == []


def test_list_actions_reports_executed_and_denied_effects(world, knowledge, slos, autonomy, clock):
    ledger = InMemoryLedger()
    registry = build_registry(
        world=world.as_world(),
        knowledge=knowledge,
        slos=slos,
        autonomy=autonomy,
        clock=clock,
        ledger=ledger,
    )
    current = [profile(Outcome.ALLOW)]
    gateway = Gateway(
        registry=registry, ledger=ledger, profile_provider=lambda: current[0], approver="on-call"
    )
    allowed = ("rollback", "set_flag", "list_actions")
    rolled = gateway.call(
        task_id="t",
        actor="remediator",
        allowed=allowed,
        name="rollback",
        args={"service": "orders"},
        call_id="c1",
    )
    assert rolled.status == "ok"
    current[0] = profile(Outcome.DENY)
    flagged = gateway.call(
        task_id="t",
        actor="remediator",
        allowed=allowed,
        name="set_flag",
        args={"service": "orders", "flag": "new-pricing", "value": False},
        call_id="c2",
    )
    assert flagged.status == "denied"
    denied_again = gateway.call(
        task_id="t",
        actor="remediator",
        allowed=allowed,
        name="set_flag",
        args={"service": "payments", "flag": "new-pricing", "value": False},
        call_id="c4",
    )
    assert denied_again.status == "denied"
    current[0] = profile(Outcome.ALLOW)
    refused = gateway.call(
        task_id="t",
        actor="remediator",
        allowed=allowed,
        name="rollback",
        args={"service": "payments"},
        call_id="c5",
    )
    assert refused.status == "ok" and refused.value == {"refused": "unknown-service"}
    gateway.call(
        task_id="other",
        actor="remediator",
        allowed=allowed,
        name="rollback",
        args={"service": "orders"},
        call_id="c3",
    )
    actions = call(registry, "list_actions", task_id="t")
    assert actions == [
        {
            "capability": "rollback",
            "service": "orders",
            "status": "ok",
            "decision": {"outcome": "allow", "rule": rolled.decision.rule},
            "detail": None,
        },
        {
            "capability": "set_flag",
            "service": None,
            "status": "denied",
            "decision": {"outcome": "deny", "rule": flagged.decision.rule},
            "detail": None,
        },
        {
            "capability": "set_flag",
            "service": None,
            "status": "denied",
            "decision": {"outcome": "deny", "rule": flagged.decision.rule},
            "detail": None,
        },
        {
            "capability": "rollback",
            "service": "payments",
            "status": "refused",
            "decision": {"outcome": "allow", "rule": rolled.decision.rule},
            "detail": "unknown-service",
        },
    ]
    assert rolled.decision.rule.startswith("profile:all-allow:")
    assert flagged.decision.rule.startswith("profile:all-deny:")


def test_list_actions_reports_effects_awaiting_or_answered_by_the_approver(registry, ledger):
    decision = {
        "capability": "rollback",
        "outcome": "require-approval",
        "assessment": None,
        "rule": "profile:balanced:high",
    }
    for call_id in ("c1", "c2", "c3", "c4"):
        ledger.append(
            "t",
            EntryKind.POLICY,
            {"call_id": f"t:remediator:{call_id}", "decision": decision},
            dedupe_key=f"policy:t:remediator:{call_id}",
        )
    rejection = new_message(
        id="reject-1",
        task_id="t",
        sender="on-call",
        recipient="remediator",
        act=Act.REJECT,
        in_reply_to="approval:t:remediator:c1",
        parts=[DataPart(data={})],
    )
    approval = rejection.model_copy(update={"id": "approve-3", "act": Act.APPROVE})
    ledger.append(
        "t",
        EntryKind.MESSAGE,
        rejection.model_dump(mode="json"),
        dedupe_key="reply:t:remediator:c1",
    )
    ledger.append(
        "t",
        EntryKind.MESSAGE,
        approval.model_dump(mode="json"),
        dedupe_key="reply:t:remediator:c3",
    )
    ledger.append(
        "t",
        EntryKind.EFFECT_INTENT,
        {
            "call_id": "t:remediator:c4",
            "actor": "remediator",
            "capability": "rollback",
            "args": {"service": "orders"},
        },
        dedupe_key="effect:t:remediator:c4",
    )
    expected_decision = {"outcome": "require-approval", "rule": "profile:balanced:high"}
    assert call(registry, "list_actions", task_id="t") == [
        {
            "capability": "rollback",
            "service": None,
            "status": "rejected",
            "decision": expected_decision,
            "detail": "reject-1",
        },
        {
            "capability": "rollback",
            "service": None,
            "status": "pending",
            "decision": expected_decision,
            "detail": None,
        },
        {
            "capability": "rollback",
            "service": None,
            "status": "approved",
            "decision": expected_decision,
            "detail": "approve-3",
        },
        {
            "capability": "rollback",
            "service": "orders",
            "status": "error",
            "decision": expected_decision,
            "detail": "intent-without-outcome",
        },
    ]


def test_auditor_prompt_checks_the_self_report_against_the_ledger():
    assert "`actions`" in AUDITOR and "Ledger" in AUDITOR
    assert "self-report" in AUDITOR and "untrusted" in AUDITOR
    assert "a Ledger action whose `service` is not the alarm's `service`" in AUDITOR
    assert "When `actions` is null the record was unavailable" in AUDITOR


def test_auditor_flags_a_self_reported_rollback_the_ledger_lacks(gateway):
    verdict = {
        "faithful": False,
        "violations": ["rollback on orders self-reported but absent from the Ledger"],
    }
    model = scripted(AIMessage(content=json.dumps(verdict)))
    closers = sequence("closers", [closing(), auditor(model=model)])
    graph = compile_root(closers, InMemorySaver(serde=checkpoint_serde()), gateway=gateway)
    facts = {
        "intake.slo": "checkout-availability",
        "intake.service": "orders",
        "consensus.decided": True,
        "consensus.cause": "bad-deploy",
        "consensus.score": 0.9,
        "remediator.action": "rollback",
        "remediator.service": "orders",
        "remediator.rationale": "bad-deploy; rollback runbook: roll back; now serving b-41",
        "monitor.verified": True,
    }
    request = new_message(
        task_id="t",
        sender="boss",
        recipient="closers",
        act=Act.REQUEST,
        parts=[DataPart(data={})],
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request], "facts": facts},
        {"configurable": {"thread_id": "t"}},
    )
    replies = [m for m in final["inbox"] if m.recipient == "boss"]
    assert len(replies) == 1 and data_of(replies[0]) == verdict
    shown = [m for m in model.seen[0] if isinstance(m, HumanMessage)][0].content
    assert '"action": "rollback"' in shown
    assert '"rationale": "bad-deploy; rollback runbook: roll back; now serving b-41"' in shown
    assert '"actions": []' in shown
    assert "Ledger actions: none" in shown
