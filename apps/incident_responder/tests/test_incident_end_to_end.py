from json import dumps, loads

import pytest
from incident_responder.offline import SCRIPTED_RUNS, alarm_message, scripted_models
from incident_responder.risk import ledger_risk_provider
from incident_responder.scenarios import SCENARIOS
from incident_responder.timeline import Row, timeline
from langchain_core.messages import AIMessage
from primitives.adapters.memory import InMemoryLedger
from primitives.adapters.scripted_model import ScriptedChatModel
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, data_of, new_message
from primitives.tasks import TaskState

ROLES = (
    "commander",
    "metrics-analyst",
    "change-analyst",
    "events-analyst",
    "skeptic",
    "remediator",
    "auditor",
    "reporter",
)


def last_data(system, task_id, sender):
    """Data of the latest message sender recorded in the task's Ledger."""
    sent = [
        e.payload
        for e in system.ledger.read(task_id)
        if e.kind is EntryKind.MESSAGE and e.payload["sender"] == sender
    ]
    merged = {}
    for part in sent[-1]["parts"]:
        if part["kind"] == "data":
            merged.update(part["data"])
    return merged


def escalation_notice(outbox):
    """Data of the one escalation inform the run delivered to on-call."""
    notices = [
        m
        for m in outbox
        if m.sender == "escalation" and m.act is Act.INFORM and m.recipient == "on-call"
    ]
    assert len(notices) == 1
    return data_of(notices[0])


def approve(request):
    return new_message(
        task_id=request.task_id,
        sender="on-call",
        recipient=request.sender,
        act=Act.APPROVE,
        in_reply_to=request.id,
    )


def test_alarm_message_is_a_cloudwatch_request_keyed_by_the_task():
    message = alarm_message(SCENARIOS["latency-flag"], "inc-7")
    assert message.id == "alarm:inc-7"
    assert (message.task_id, message.sender, message.recipient) == (
        "inc-7",
        "cloudwatch",
        "incident",
    )
    assert message.act is Act.REQUEST
    assert message.parts == (DataPart(data={"slo": "checkout-latency"}),)


def test_scripted_models_refuse_an_unknown_scenario():
    with pytest.raises(KeyError):
        scripted_models("martians", "hierarchical", "react")


def test_scripted_runs_cover_every_scenario_under_every_composition_and_commander():
    assert len(SCRIPTED_RUNS) == len(SCENARIOS) * 6
    assert {scenario for scenario, _, _ in SCRIPTED_RUNS} == set(SCENARIOS)
    with pytest.raises(KeyError):
        scripted_models("noise", "mesh", "react")


def test_bad_deploy_needs_approval_then_heals(system_for):
    s, world, clock = system_for("bad-deploy")
    r = s.runtime.submit(alarm_message(SCENARIOS["bad-deploy"], "inc-1"))
    assert r.state is TaskState.INPUT_REQUIRED
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    assert data_of(req)["capability"] == "rollback"
    assert data_of(req)["decision"]["assessment"] == {
        "likelihood": "B",
        "severity": 5,
        "score": 10,
        "level": "high",
    }
    assert world.current("orders").version == "v42"
    done = s.runtime.submit(
        new_message(
            task_id="inc-1",
            sender="on-call",
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )
    )
    assert done.state is TaskState.COMPLETED and world.current("orders").version != "v42"
    notice = escalation_notice(done.outbox)
    assert (notice["outcome"], notice["reasons"]) == ("resolved", [])
    assert (notice["cause"], notice["action"], notice["verified"]) == (
        "bad-deploy",
        "rollback",
        True,
    )
    assert notice["postmortem_id"] == "agent/postmortem-inc-1" and notice["scores"]
    rows = [r.what for r in timeline(s.ledger, "inc-1")]
    assert any("rollback require-approval (B/5=10 high)" in w for w in rows)
    assert last_data(s, "inc-1", "monitor")["verified"] is True
    assert last_data(s, "inc-1", "auditor") == {"faithful": True, "violations": []}
    assert last_data(s, "inc-1", "reporter")["postmortem_id"] == "agent/postmortem-inc-1"


def test_reporter_writes_from_the_alarm_closing_verification_and_audit(system_for):
    factory = scripted_models("bad-deploy", "hierarchical", "react")
    s, _, _ = system_for("bad-deploy", models=factory)
    r = s.runtime.submit(alarm_message(SCENARIOS["bad-deploy"], "inc-9"))
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    s.runtime.submit(approve(req))
    request = loads(factory("reporter").seen[-1][-1].text)
    assert set(request) == {"alarm", "closing", "verification", "audit"}
    assert request["closing"]["cause"] == "bad-deploy"
    assert request["closing"]["actions"][0]["capability"] == "rollback"
    assert request["verification"]["verified"] is True
    assert request["audit"] == {"faithful": True, "violations": []}
    assert request["alarm"]["slo"] == "checkout-availability"


def test_bad_deploy_scripts_are_consumed_exactly_across_the_approval(system_for):
    factory = scripted_models("bad-deploy", "hierarchical", "react")
    s, _, _ = system_for("bad-deploy", models=factory)
    request = next(
        m
        for m in s.runtime.submit(alarm_message(SCENARIOS["bad-deploy"], "inc-1")).outbox
        if m.act is Act.REQUEST
    )
    assert len(factory("remediator").seen) == 2
    s.runtime.submit(approve(request))
    for role in ROLES:
        model = factory(role)
        assert len(model.seen) == len(model.responses), role


@pytest.mark.parametrize(
    "scenario,composition,commander,unused",
    [
        ("latency-flag", "hierarchical", "react", ()),
        ("noise", "hierarchical", "react", ("remediator",)),
        ("noise", "hierarchical", "plan-execute", ()),
        ("bad-deploy", "flat", "react", ()),
        ("noise", "flat", "react", ("remediator",)),
    ],
)
def test_scripts_are_never_over_consumed(system_for, scenario, composition, commander, unused):
    factory = scripted_models(scenario, composition, commander)
    s, _, _ = system_for(scenario, composition=composition, commander=commander, models=factory)
    result = s.runtime.submit(alarm_message(SCENARIOS[scenario], "inc-4"))
    for request in [m for m in result.outbox if m.act is Act.REQUEST]:
        result = s.runtime.submit(approve(request))
    assert result.state is TaskState.COMPLETED
    for role in ROLES:
        model = factory(role)
        expected = 0 if role in unused else len(model.responses)
        assert len(model.seen) == expected <= len(model.responses), role


def test_latency_flag_runs_automatically_and_notifies(system_for):
    s, world, _ = system_for("latency-flag")
    r = s.runtime.submit(alarm_message(SCENARIOS["latency-flag"], "inc-2"))
    assert r.state is TaskState.COMPLETED and world.get("orders")["slow_inventory"] is False
    assert any(m.act is Act.INFORM and m.recipient == "on-call" for m in r.outbox)
    rows = [r.what for r in timeline(s.ledger, "inc-2")]
    assert any("set_flag notify (B/3=6 medium)" in w for w in rows)
    assert "effect set_flag ok" in rows


def test_latency_flag_under_the_demo_budget_is_allowed_by_urgency(system_for):
    s, world, _ = system_for("latency-flag", profile="demo")
    r = s.runtime.submit(alarm_message(SCENARIOS["latency-flag"], "inc-2"))
    assert r.state is TaskState.COMPLETED and world.get("orders")["slow_inventory"] is False
    assert not any(
        m.act is Act.INFORM and m.recipient == "on-call" and m.sender != "escalation"
        for m in r.outbox
    )
    assert escalation_notice(r.outbox)["outcome"] == "resolved"
    decisions = [
        e.payload["decision"] for e in s.ledger.read("inc-2") if e.kind is EntryKind.POLICY
    ]
    assert [(d["outcome"], d["rule"]) for d in decisions if "rule" in d] == [
        ("allow", "urgency:medium"),
        ("allow", "profile:balanced:low"),
    ]


def test_noise_executes_no_effect(system_for):
    s, world, _ = system_for("noise")
    flags = world.get("orders")
    r = s.runtime.submit(alarm_message(SCENARIOS["noise"], "inc-3"))
    intents = [
        e.payload["capability"] for e in s.ledger.read("inc-3") if e.kind is EntryKind.EFFECT_INTENT
    ]
    assert r.state is TaskState.COMPLETED and intents == ["ingest_document"]
    assert world.current("orders").version == "v42" and world.get("orders") == flags
    result = last_data(s, "inc-3", "commander")
    assert result["cause"] == "no-incident" and result["action"] is None
    assert "nothing to do" in result["summary"]
    closing = last_data(s, "inc-3", "closing")
    assert closing["decided"] is True and closing["cause"] == "no-incident"
    assert closing["actions"] == [] and closing["action"] is None
    notice = escalation_notice(r.outbox)
    assert (notice["outcome"], notice["reasons"]) == ("nothing-to-do", [])
    assert notice["cause"] == "no-incident" and notice["action"] is None


@pytest.mark.parametrize(
    "composition,commander",
    [
        ("single", "react"),
        ("flat", "react"),
        ("hierarchical", "plan-execute"),
        ("flat", "plan-execute"),
    ],
)
def test_bad_deploy_every_topology_reaches_approval(system_for, composition, commander):
    s, _, _ = system_for("bad-deploy", composition=composition, commander=commander)
    r = s.runtime.submit(alarm_message(SCENARIOS["bad-deploy"], "inc-9"))
    assert r.state is TaskState.INPUT_REQUIRED
    assert [data_of(m)["capability"] for m in r.outbox if m.act is Act.REQUEST] == ["rollback"]


@pytest.mark.parametrize("composition,commander", [("single", "react"), ("flat", "plan-execute")])
def test_bad_deploy_every_topology_heals_after_approval(system_for, composition, commander):
    s, world, _ = system_for("bad-deploy", composition=composition, commander=commander)
    r = s.runtime.submit(alarm_message(SCENARIOS["bad-deploy"], "inc-9"))
    request = next(m for m in r.outbox if m.act is Act.REQUEST)
    assert s.runtime.submit(approve(request)).state is TaskState.COMPLETED
    assert world.current("orders").version == "v41"
    assert last_data(s, "inc-9", "auditor")["faithful"] is True


def test_timeline_projects_messages_policy_effects_and_states():
    ledger = InMemoryLedger()
    alarm = alarm_message(SCENARIOS["bad-deploy"], "t")
    ledger.append("t", EntryKind.TASK_STATE, {"state": "submitted", "at": 0.0})
    ledger.append("t", EntryKind.MESSAGE, alarm.model_dump(mode="json"))
    ledger.append("t", EntryKind.INBOX, alarm.model_dump(mode="json"))
    ledger.append(
        "t",
        EntryKind.CAPABILITY_CALL,
        {
            "call_id": "q",
            "actor": "metrics-analyst",
            "capability": "bubbleup",
            "args": {},
            "result": {"status": "ok"},
        },
    )
    ledger.append("t", EntryKind.MESSAGE, alarm.model_dump(mode="json"), dedupe_key="reply:x")
    decision = {
        "capability": "rollback",
        "outcome": "require-approval",
        "assessment": {"likelihood": "B", "severity": 5, "score": 10, "level": "high"},
        "rule": "profile:balanced:high",
    }
    ledger.append("t", EntryKind.POLICY, {"call_id": "c", "decision": decision})
    ledger.append(
        "t",
        EntryKind.EFFECT_INTENT,
        {"call_id": "c", "actor": "remediator", "capability": "rollback", "args": {}},
    )
    ledger.append(
        "t",
        EntryKind.EFFECT_OUTCOME,
        {"call_id": "c", "capability": "rollback", "result": {"status": "ok"}},
    )
    ledger.append("t", EntryKind.POLICY, {"refusal": "forged-sender", "message": "m", "from": "x"})
    ledger.append("t", EntryKind.POLICY, {"notified": "notify:c", "recipient": "on-call"})
    assert timeline(ledger, "t") == [
        Row(seq=1, kind="state", who="runtime", what="state submitted"),
        Row(seq=2, kind="message", who="cloudwatch", what="cloudwatch -> incident request"),
        Row(seq=4, kind="query", who="metrics-analyst", what="metrics-analyst query bubbleup"),
        Row(
            seq=6,
            kind="policy",
            who="gateway",
            what="policy rollback require-approval (B/5=10 high)",
        ),
        Row(seq=7, kind="effect", who="remediator", what="effect rollback intent"),
        Row(seq=8, kind="effect", who="remediator", what="effect rollback ok"),
        Row(seq=9, kind="policy", who="runtime", what="policy refusal forged-sender"),
        Row(seq=10, kind="policy", who="runtime", what="policy notified on-call"),
    ]


def test_timeline_of_an_unknown_task_is_empty():
    assert timeline(InMemoryLedger(), "missing") == []


def test_track_record_comes_from_the_monitors_verify_call_in_an_earlier_run(system_for):
    system, _, _ = system_for("bad-deploy")
    first = system.runtime.submit(alarm_message(SCENARIOS["bad-deploy"], "inc-1"))
    request = next(m for m in first.outbox if m.act is Act.REQUEST)
    system.runtime.submit(approve(request))
    entries = system.ledger.read("inc-1")
    rollback = next(
        e.seq
        for e in entries
        if e.kind is EntryKind.EFFECT_OUTCOME and e.payload["capability"] == "rollback"
    )
    checks = [
        e
        for e in entries
        if e.kind is EntryKind.CAPABILITY_CALL
        and e.payload["capability"] == "verify"
        and e.payload["actor"] == "monitor"
    ]
    assert [e.payload["result"]["value"]["verified"] for e in checks] == [True]
    assert checks[0].seq > rollback
    provider = ledger_risk_provider(system.ledger)
    context, _ = provider("inc-2", "remediator", system.registry.get("rollback"), {})
    assert context.succeeded_before


def rogue_remediator_models():
    """The noise script, except a remediator that flips a flag although nothing was decided."""
    base = scripted_models("noise", "hierarchical", "plan-execute")
    rogue = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "set_flag",
                        "args": {"service": "orders", "flag": "checkout_v2", "value": True},
                        "id": "r-1",
                    }
                ],
            ),
            AIMessage(
                content=dumps({"action": None, "service": None, "at": None, "rationale": "none"})
            ),
        ]
    )
    return lambda role: rogue if role == "remediator" else base(role)


def test_an_effect_without_a_backing_decision_is_denied(system_for):
    s, world, _ = system_for("noise", commander="plan-execute", models=rogue_remediator_models())
    flags = dict(world.get("orders"))
    r = s.runtime.submit(alarm_message(SCENARIOS["noise"], "inc-r"))
    entries = s.ledger.read("inc-r")
    denied = [
        e.payload
        for e in entries
        if e.kind is EntryKind.POLICY
        and e.payload.get("decision", {}).get("capability") == "set_flag"
    ]
    intents = [e.payload["capability"] for e in entries if e.kind is EntryKind.EFFECT_INTENT]
    assert r.state is TaskState.COMPLETED
    assert [(p["decision"]["outcome"], p["decision"]["rule"]) for p in denied] == [
        ("deny", "guardrail:no-decision")
    ]
    assert denied[0]["evidence"]["backed"] is False
    assert "set_flag" not in intents and world.get("orders") == flags
    notice = escalation_notice(r.outbox)
    assert notice["outcome"] == "escalate"
    assert "denied set_flag (guardrail:no-decision)" in notice["reasons"]


def test_flat_remediation_before_review_is_denied(system_for):
    base = scripted_models("latency-flag", "flat", "react")
    early = ScriptedChatModel(
        responses=[
            AIMessage(content=dumps({"delegate": "fix", "request": "fix it now"})),
            AIMessage(content=dumps({"result": "done"})),
        ]
    )

    def models(role):
        return early if role == "commander" else base(role)

    s, world, _ = system_for("latency-flag", composition="flat", models=models)
    flags = dict(world.get("orders"))
    r = s.runtime.submit(alarm_message(SCENARIOS["latency-flag"], "inc-f"))
    entries = s.ledger.read("inc-f")
    decisions = [
        (e.payload["decision"]["outcome"], e.payload["decision"]["rule"], e.payload["evidence"])
        for e in entries
        if e.kind is EntryKind.POLICY
        and e.payload.get("decision", {}).get("capability") == "set_flag"
    ]
    intents = [e.payload["capability"] for e in entries if e.kind is EntryKind.EFFECT_INTENT]
    assert r.state is TaskState.COMPLETED
    assert [(o, rule) for o, rule, _ in decisions] == [("deny", "guardrail:no-decision")]
    assert decisions[0][2]["backed"] is False
    assert "set_flag" not in intents and world.get("orders") == flags
