from json import dumps, loads
from types import MappingProxyType

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from primitives.gateway import CallResult
from primitives.ledger import EntryKind
from primitives.messages import Act, Message, new_message
from primitives.policy import AutonomyProfile, Outcome, Urgency
from primitives.risk import RiskContext, RiskLevel
from primitives.state import checkpoint_serde
from pytest import raises


def test_refuses_undeclared_capability(gw, calls):
    r = gw.call(
        task_id="t", actor="a", allowed=["list_deploys"], name="rollback", args={}, call_id="c1"
    )
    assert r.status == "refused"
    assert [e.kind for e in gw.ledger.read("t")] == [EntryKind.CAPABILITY_CALL]
    assert calls == []


def test_balanced_rollback_interrupts_then_runs_on_approve(graph_with_gateway, ledger):
    cfg = {"configurable": {"thread_id": "t"}}
    out = graph_with_gateway.invoke({}, cfg)
    req = out["__interrupt__"][0].value.request
    approval = new_message(
        task_id="t", sender="on-call", recipient="remediator", act=Act.APPROVE, in_reply_to=req.id
    )
    out = graph_with_gateway.invoke(Command(resume=approval), cfg)
    assert out["result"].status == "ok"
    kinds = [e.kind for e in ledger.read("t")]
    assert kinds.index(EntryKind.EFFECT_INTENT) < kinds.index(EntryKind.EFFECT_OUTCOME)


def test_wrong_reply_keeps_waiting(graph_with_gateway):
    cfg = {"configurable": {"thread_id": "t2"}}
    graph_with_gateway.invoke({}, cfg)
    stray = new_message(
        task_id="t2", sender="mallory", recipient="remediator", act=Act.APPROVE, in_reply_to="nope"
    )
    out = graph_with_gateway.invoke(Command(resume=stray), cfg)
    assert "__interrupt__" in out


def test_reply_for_another_task_keeps_waiting(graph_with_gateway, ledger, calls):
    cfg = {"configurable": {"thread_id": "t7"}}
    req = graph_with_gateway.invoke({}, cfg)["__interrupt__"][0].value.request
    elsewhere = new_message(
        task_id="other",
        sender="on-call",
        recipient="remediator",
        act=Act.APPROVE,
        in_reply_to=req.id,
    )
    out = graph_with_gateway.invoke(Command(resume=elsewhere), cfg)
    assert "__interrupt__" in out and calls == []
    refusals = [e.payload.get("refusal") for e in ledger.read("t7") if e.kind is EntryKind.POLICY]
    assert "wrong-task" in refusals


def test_intent_without_outcome_is_not_rerun(gw, ledger, calls, risk_inputs):
    ledger.append("t", EntryKind.EFFECT_INTENT, {"capability": "set_flag"}, dedupe_key="effect:c9")
    risk_inputs["context"] = RiskContext(decision_score=0.95)
    r = gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": False},
        call_id="c9",
    )
    assert r.status == "error" and r.detail == "intent-without-outcome" and calls == []


def test_query_runs_handler_and_records_call_with_args(gw, ledger, calls):
    r = gw.call(
        task_id="t",
        actor="a",
        allowed=["list_deploys"],
        name="list_deploys",
        args={"service": "api"},
        call_id="q1",
    )
    assert r.status == "ok" and r.value == ["api@v1", "api@v2"]
    entries = ledger.read("t")
    assert [e.kind for e in entries] == [EntryKind.CAPABILITY_CALL]
    assert entries[0].payload["args"] == {"service": "api"}
    assert calls == [("list_deploys", {"service": "api"})]


def test_invalid_args_is_error(gw, calls):
    r = gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x"},
        call_id="c2",
    )
    assert r.status == "error" and calls == []


def test_human_requested_low_risk_effect_runs_without_notification(gw, ledger, calls):
    r = gw.call_for_human(
        task_id="t", human="on-call", name="set_flag", args={"flag": "x", "on": True}, call_id="c3"
    )
    assert r.status == "ok" and r.value == "x=True"
    assert [e.kind for e in ledger.read("t")] == [
        EntryKind.POLICY,
        EntryKind.EFFECT_INTENT,
        EntryKind.EFFECT_OUTCOME,
    ]
    decision = ledger.find("t", "policy:c3").payload["decision"]
    assert decision["assessment"]["likelihood"] == "A"


def test_actor_cannot_claim_a_human_request(gw, ledger, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.1, requested_by_human=True)
    r = gw.call(task_id="t", actor="a", allowed=["rollback"], name="rollback", args={}, call_id="c")
    assert r.status == "denied"
    assert ledger.find("t", "policy:c").payload["decision"]["assessment"]["likelihood"] == "E"


def test_risk_provider_receives_task_actor_and_capability(gw, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.95)
    gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="c",
    )
    assert risk_inputs["seen"] == [("t", "a", "set_flag")]
    assert risk_inputs["facts"] == [{}]


def test_risk_provider_receives_the_callers_facts(gw, risk_inputs):
    gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="c",
        facts={"consensus.score": 0.9},
    )
    assert risk_inputs["facts"] == [{"consensus.score": 0.9}]


def test_human_requests_reach_the_risk_provider_without_facts(gw, risk_inputs):
    gw.call_for_human(
        task_id="t", human="on-call", name="set_flag", args={"flag": "x", "on": True}, call_id="c"
    )
    assert risk_inputs["facts"] == [{}]


def test_policy_record_shows_the_evidence_it_decided_on(gw, ledger, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.8, succeeded_before=True)
    risk_inputs["urgency"] = Urgency(fast_burn=True, budget_remaining=0.4)
    gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="c",
    )
    assert ledger.find("t", "policy:c").payload["evidence"] == {
        "decision_score": 0.8,
        "succeeded_before": True,
        "backed": None,
        "fast_burn": True,
        "budget_remaining": 0.4,
    }


def test_an_unbacked_effect_is_denied_and_recorded_with_its_evidence(gw, ledger, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.9, backed=False)
    r = gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="c",
    )
    entry = ledger.find("t", "policy:c")
    assert r.status == "denied" and r.decision.rule == "guardrail:no-decision"
    assert entry.payload["evidence"]["backed"] is False
    assert ledger.find("t", "effect:c") is None


def test_urgency_comes_from_the_risk_provider(gw, ledger, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.95)
    risk_inputs["urgency"] = Urgency(fast_burn=True, budget_remaining=0.1)
    r = gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="c",
    )
    assert r.decision is not None and r.decision.rule == "urgency:medium"
    assert ledger.find("t", "notify:c") is None


def test_medium_risk_effect_notifies_approver_through_the_ledger(gw, ledger, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.95)
    r = gw.call(
        task_id="t",
        actor="a",
        allowed=["set_flag"],
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="c4",
    )
    assert r.status == "ok"
    entry = ledger.find("t", "notify:c4")
    assert entry is not None and entry.kind is EntryKind.MESSAGE
    notice = Message.model_validate(entry.payload)
    assert notice.act is Act.INFORM and notice.recipient == "on-call" and notice.sender == "a"


def test_extreme_risk_is_denied(gw, calls, risk_inputs):
    risk_inputs["context"] = RiskContext(decision_score=0.1)
    r = gw.call(task_id="t", actor="a", allowed=["rollback"], name="rollback", args={}, call_id="c")
    assert r.status == "denied" and r.decision is not None and calls == []


def test_recorded_outcome_is_replayed_without_rerun(gw, calls):
    kwargs = {
        "task_id": "t",
        "human": "on-call",
        "name": "set_flag",
        "args": {"flag": "x", "on": True},
        "call_id": "c6",
    }
    first = gw.call_for_human(**kwargs)
    second = gw.call_for_human(**kwargs)
    assert first == second and len(calls) == 1


def test_first_call_returns_the_recorded_json_form(gw):
    kwargs = {
        "task_id": "t",
        "actor": "a",
        "allowed": ["list_deploys"],
        "name": "list_deploys",
        "args": {"service": "api"},
    }
    first = gw.call(**kwargs, call_id="q")
    assert first == CallResult.model_validate(gw.ledger.find("t", "call:q").payload["result"])


def test_call_id_reused_for_another_capability_is_a_conflict(gw, ledger, calls):
    gw.call(
        task_id="t",
        actor="a",
        allowed=["list_deploys", "set_flag"],
        name="list_deploys",
        args={},
        call_id="shared",
    )
    r = gw.call_for_human(
        task_id="t",
        human="on-call",
        name="set_flag",
        args={"flag": "x", "on": True},
        call_id="shared",
    )
    assert r.status == "error" and r.detail == "call-id-conflict"
    assert calls == [("list_deploys", {"service": "svc"})]
    assert ledger.find("t", "effect:shared") is None


def test_effect_call_id_reused_for_another_effect_is_a_conflict(gw, calls):
    gw.call_for_human(
        task_id="t", human="on-call", name="set_flag", args={"flag": "x", "on": True}, call_id="e"
    )
    r = gw.call_for_human(task_id="t", human="on-call", name="restart", args={}, call_id="e")
    assert r.status == "error" and r.detail == "call-id-conflict"
    assert [name for name, _ in calls] == ["set_flag"]


def test_reject_reply_does_not_run_effect(graph_with_gateway, ledger, calls):
    cfg = {"configurable": {"thread_id": "t3"}}
    out = graph_with_gateway.invoke({}, cfg)
    req = out["__interrupt__"][0].value.request
    rejection = new_message(
        task_id="t3", sender="on-call", recipient="remediator", act=Act.REJECT, in_reply_to=req.id
    )
    out = graph_with_gateway.invoke(Command(resume=rejection), cfg)
    assert out["result"].status == "rejected" and calls == []
    assert EntryKind.EFFECT_INTENT not in [e.kind for e in ledger.read("t3")]


def test_valid_reply_after_stray_runs_effect_once(graph_with_gateway, ledger, calls):
    cfg = {"configurable": {"thread_id": "t4"}}
    out = graph_with_gateway.invoke({}, cfg)
    req = out["__interrupt__"][0].value.request
    stray = new_message(
        task_id="t4", sender="mallory", recipient="remediator", act=Act.APPROVE, in_reply_to=req.id
    )
    out = graph_with_gateway.invoke(Command(resume=stray), cfg)
    assert out["__interrupt__"][0].value.request.id == req.id
    approval = new_message(
        task_id="t4", sender="on-call", recipient="remediator", act=Act.APPROVE, in_reply_to=req.id
    )
    out = graph_with_gateway.invoke(Command(resume=approval), cfg)
    assert out["result"].status == "ok" and len(calls) == 1
    kinds = [e.kind for e in ledger.read("t4")]
    assert kinds == [
        EntryKind.POLICY,
        EntryKind.POLICY,
        EntryKind.MESSAGE,
        EntryKind.EFFECT_INTENT,
        EntryKind.EFFECT_OUTCOME,
    ]


def test_profile_tightened_before_resume_denies(graph_with_gateway, active_profile, ledger, calls):
    cfg = {"configurable": {"thread_id": "t5"}}
    out = graph_with_gateway.invoke({}, cfg)
    req = out["__interrupt__"][0].value.request
    active_profile["profile"] = AutonomyProfile(
        name="locked",
        outcomes={
            RiskLevel.LOW: Outcome.ALLOW,
            RiskLevel.MEDIUM: Outcome.NOTIFY,
            RiskLevel.HIGH: Outcome.DENY,
            RiskLevel.EXTREME: Outcome.DENY,
        },
    )
    approval = new_message(
        task_id="t5", sender="on-call", recipient="remediator", act=Act.APPROVE, in_reply_to=req.id
    )
    out = graph_with_gateway.invoke(Command(resume=approval), cfg)
    assert out["result"].status == "denied" and calls == []
    assert ledger.find("t5", "policy-tightened:remediator:t5:rollback:deny") is not None


def test_looser_profile_on_reexecution_never_loosens(gw, active_profile, calls, risk_inputs):
    kwargs = {
        "task_id": "t",
        "actor": "a",
        "allowed": ["rollback"],
        "name": "rollback",
        "args": {},
        "call_id": "c10",
    }
    risk_inputs["context"] = RiskContext(decision_score=0.1)
    assert gw.call(**kwargs).status == "denied"
    active_profile["profile"] = AutonomyProfile(
        name="loose",
        outcomes={
            RiskLevel.LOW: Outcome.ALLOW,
            RiskLevel.MEDIUM: Outcome.ALLOW,
            RiskLevel.HIGH: Outcome.ALLOW,
            RiskLevel.EXTREME: Outcome.DENY,
        },
    )
    risk_inputs["context"] = RiskContext(decision_score=0.95, succeeded_before=True)
    assert gw.call(**kwargs).status == "denied"
    assert calls == []


def test_failing_handler_outcome_is_recorded_and_replayed(gw, ledger, calls):
    kwargs = {"task_id": "t", "human": "on-call", "name": "restart", "args": {}, "call_id": "c11"}
    first = gw.call_for_human(**kwargs)
    assert first.status == "error" and first.detail == "RuntimeError: restart of svc failed"
    assert ledger.find("t", "outcome:c11").payload["result"]["status"] == "error"
    second = gw.call_for_human(**kwargs)
    assert second == first and len(calls) == 1


def test_unserializable_result_is_recorded_as_error(gw, ledger, calls):
    r = gw.call_for_human(task_id="t", human="on-call", name="snapshot", args={}, call_id="c12")
    assert r.status == "error" and r.detail == "unserializable-result" and len(calls) == 1
    assert ledger.find("t", "outcome:c12").payload["result"]["detail"] == "unserializable-result"


def test_interrupt_inside_handler_propagates(gw):
    def act(state: dict) -> dict:
        r = gw.call_for_human(task_id="t6", human="on-call", name="drain", args={}, call_id="c13")
        return {"result": r}

    builder = StateGraph(dict)
    builder.add_node("act", act)
    builder.add_edge(START, "act")
    builder.add_edge("act", END)
    graph = builder.compile(checkpointer=InMemorySaver(serde=checkpoint_serde()))
    out = graph.invoke({}, {"configurable": {"thread_id": "t6"}})
    assert out["__interrupt__"][0].value == "confirm drain"


def test_replay_reappends_a_notification_lost_after_the_outcome(
    gw, ledger, risk_inputs, monkeypatch
):
    risk_inputs["context"] = RiskContext(decision_score=0.95)
    original = ledger.append

    def crash_on_notify(task_id, kind, payload, *, dedupe_key=None, trace_id=None):
        if dedupe_key == "notify:c5":
            raise RuntimeError("worker died")
        return original(task_id, kind, payload, dedupe_key=dedupe_key, trace_id=trace_id)

    kwargs = {
        "task_id": "t",
        "actor": "a",
        "allowed": ["set_flag"],
        "name": "set_flag",
        "args": {"flag": "x", "on": True},
        "call_id": "c5",
    }
    monkeypatch.setattr(ledger, "append", crash_on_notify)
    with raises(RuntimeError):
        gw.call(**kwargs)
    monkeypatch.setattr(ledger, "append", original)
    assert ledger.find("t", "outcome:c5") is not None and ledger.find("t", "notify:c5") is None
    assert gw.call(**kwargs).status == "ok"
    entry = ledger.find("t", "notify:c5")
    assert entry is not None and Message.model_validate(entry.payload).recipient == "on-call"
    gw.call(**kwargs)
    assert sum(1 for e in ledger.read("t") if e.dedupe_key == "notify:c5") == 1


def test_capability_calls_record_who_asked(gw, ledger):
    gw.call(
        task_id="t", actor="a", allowed=["list_deploys"], name="list_deploys", args={}, call_id="q1"
    )
    gw.call(task_id="t", actor="a", allowed=[], name="list_deploys", args={}, call_id="q2")
    gw.call_for_human(task_id="t", human="on-call", name="list_deploys", args={}, call_id="q3")
    recorded = [ledger.find("t", f"call:q{n}").payload for n in (1, 2, 3)]
    assert [(p["actor"], p["human"]) for p in recorded] == [
        ("a", False),
        ("a", False),
        ("on-call", True),
    ]


class _Opaque:
    def __repr__(self) -> str:
        return "<opaque>"


def test_report_stringifies_nested_values_json_cannot_hold(gw):
    loop: dict = {}
    loop["self"] = loop
    call = {
        "capability": "q",
        "args": {
            "at": _Opaque(),
            "tags": frozenset({"a"}),
            "pair": ("x", 1),
            "deep": [{"obj": _Opaque(), 3: "three"}],
            "loop": loop,
        },
    }
    gw.report(task_id="t", actor="remote", calls=[call], origin="remote", key="r1")
    payload = gw.ledger.read("t")[0].payload
    assert loads(dumps(payload)) == payload
    args = payload["args"]
    assert args["at"] == "<opaque>"
    assert args["tags"] == "frozenset({'a'})"
    assert args["pair"] == ["x", 1]
    assert args["deep"] == [{"obj": "<opaque>", "3": "three"}]
    assert args["loop"] == {"self": "{'self': {...}}"}
    assert payload["actor"] == "remote" and payload["origin"] == "remote"


def test_report_keeps_json_values_as_they_are(gw):
    call = {"capability": "q", "args": {"n": 1, "x": 0.5, "ok": True, "none": None, "l": [1, "a"]}}
    gw.report(task_id="t", actor="remote", calls=[call], origin="remote", key="r1")
    assert gw.ledger.read("t")[0].payload == {**call, "actor": "remote", "origin": "remote"}


def test_report_keeps_entries_whose_keys_collide_once_stringified(gw):
    call = {"capability": "q", "args": MappingProxyType({1: "int", "1": "str", "1#2": "taken"})}
    gw.report(task_id="t", actor="remote", calls=[call], origin="remote", key="r1")
    assert gw.ledger.read("t")[0].payload["args"] == {"1": "int", "1#2": "str", "1#2#2": "taken"}
