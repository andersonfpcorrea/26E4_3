from langgraph.checkpoint.memory import InMemorySaver
from primitives.actors import ActorContext, FunctionActor
from primitives.adapters.memory import InMemoryLeases, InMemoryLedger
from primitives.capabilities import CapabilityRegistry, EffectProfile, Mode, Reach, capability
from primitives.composition import sequence
from primitives.gateway import Gateway
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, Message, data_of, new_message
from primitives.policy import PROFILES
from primitives.runtime import DEFAULT_TIMINGS, Concurrency, Runtime
from primitives.state import checkpoint_serde
from primitives.tasks import TaskState
from pydantic import BaseModel
from pytest import mark, raises


def test_duplicate_submit_is_ignored(rt, alarm):
    rt.submit(alarm)
    assert rt.submit(alarm).duplicate


def test_approval_flow_resumes_and_completes(rt, alarm):
    r = rt.submit(alarm)
    assert r.state is TaskState.INPUT_REQUIRED
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    done = rt.submit(
        new_message(
            task_id=r.task_id,
            sender="on-call",
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )
    )
    assert done.state is TaskState.COMPLETED


def test_reply_from_unbound_sender_keeps_waiting(rt, alarm):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    out = rt.submit(
        new_message(
            task_id=r.task_id,
            sender="mallory",
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )
    )
    assert out.state is TaskState.INPUT_REQUIRED
    assert out.outbox == ()
    assert _refusals(rt, r.task_id) == ["wrong-sender"]
    assert rt.state(r.task_id) is TaskState.INPUT_REQUIRED


def test_reply_to_no_pending_request_is_refused(rt, alarm):
    r = rt.submit(alarm)
    stray = new_message(
        task_id=r.task_id, sender="on-call", recipient="ops", act=Act.APPROVE, in_reply_to="nope"
    )
    out = rt.submit(stray)
    assert out.state is TaskState.INPUT_REQUIRED
    assert [(m.recipient, m.act, data_of(m)) for m in out.outbox] == [
        ("on-call", Act.ERROR, {"error": "no-pending-request"})
    ]
    assert _refusals(rt, r.task_id) == ["no-pending-request"]
    assert rt.state(r.task_id) is TaskState.INPUT_REQUIRED


def _refusals(runtime, task_id):
    return [
        e.payload["refusal"]
        for e in runtime.ledger.read(task_id)
        if e.kind is EntryKind.POLICY and "refusal" in e.payload
    ]


def test_busy_task_enqueues_then_drains(rt_with_held_lease, held_leases, follow_up):
    assert rt_with_held_lease.submit(follow_up).state == "queued"
    held_leases.release(follow_up.task_id, "other-worker")
    rt_with_held_lease.tick()
    assert _drained(rt_with_held_lease, follow_up.task_id) == [follow_up.id]
    assert rt_with_held_lease.state(follow_up.task_id) is TaskState.INPUT_REQUIRED


def test_busy_task_rejects_under_reject_policy(rt_reject_with_held_lease, follow_up):
    r = rt_reject_with_held_lease.submit(follow_up)
    assert r.outbox[0].act is Act.ERROR


def test_busy_rejected_message_can_be_retried(rt_reject_with_held_lease, held_leases, follow_up):
    rt_reject_with_held_lease.submit(follow_up)
    held_leases.release(follow_up.task_id, "other-worker")
    retry = rt_reject_with_held_lease.submit(follow_up)
    assert not retry.duplicate
    assert retry.state is TaskState.INPUT_REQUIRED


def test_expiry_denies(rt, alarm, fake_clock):
    r = rt.submit(alarm)
    fake_clock.advance(301)
    assert any(m.act is Act.INFORM for m in rt.tick())
    fake_clock.advance(1500)
    rt.tick()
    assert rt.state(r.task_id) in {TaskState.COMPLETED, TaskState.FAILED}
    assert any(e.payload.get("sender") == "policy:expiry" for e in rt.ledger.read(r.task_id))


def test_completed_run_delivers_result_to_caller(rt, alarm):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    assert req.recipient == "on-call"
    done = rt.submit(
        new_message(
            task_id=r.task_id,
            sender="on-call",
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )
    )
    assert [(m.sender, m.recipient, m.act) for m in done.outbox] == [
        ("remediator", "pager", Act.RESULT)
    ]
    assert data_of(done.outbox[0]) == {"status": "ok"}


def test_state_transitions_are_recorded_in_order(rt, alarm):
    rt.submit(alarm)
    states = [
        e.payload["state"] for e in rt.ledger.read(alarm.task_id) if e.kind is EntryKind.TASK_STATE
    ]
    assert states == ["submitted", "working", "input-required"]


def test_backlog_is_processed_before_a_new_message(
    rt_with_held_lease, held_leases, alarm, follow_up
):
    rt_with_held_lease.submit(follow_up)
    held_leases.release(follow_up.task_id, "other-worker")
    first = rt_with_held_lease.submit(alarm)
    assert first.state == "queued"
    assert _drained(rt_with_held_lease, alarm.task_id) == [follow_up.id]
    req = next(m for m in first.outbox if m.act is Act.REQUEST)
    approval = new_message(
        task_id=alarm.task_id,
        sender="on-call",
        recipient=req.sender,
        act=Act.APPROVE,
        in_reply_to=req.id,
    )
    done = rt_with_held_lease.submit(approval)
    assert done.state is TaskState.COMPLETED
    assert _drained(rt_with_held_lease, alarm.task_id) == [follow_up.id, approval.id, alarm.id]
    refusal = next(m for m in done.outbox if m.act is Act.ERROR)
    assert refusal.in_reply_to == alarm.id


def _drained(runtime, task_id):
    return [
        e.payload["message_id"]
        for e in runtime.ledger.read(task_id)
        if e.kind is EntryKind.INBOX_DONE
    ]


def test_reminder_is_sent_once(rt, alarm, fake_clock):
    rt.submit(alarm)
    fake_clock.advance(301)
    first = rt.tick()
    fake_clock.advance(10)
    second = rt.tick()
    assert [m.recipient for m in first] == ["on-call"]
    assert second == []


def test_invalid_replies_do_not_postpone_expiry(rt, alarm, fake_clock):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    fake_clock.advance(1000)
    rt.submit(
        new_message(
            task_id=r.task_id,
            sender="mallory",
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )
    )
    fake_clock.advance(801)
    delivered = rt.tick()
    assert rt.state(r.task_id) is TaskState.COMPLETED
    assert [data_of(m) for m in delivered if m.recipient == "pager"] == [{"status": "rejected"}]


def test_cancel_while_busy_under_interrupt_policy(make_runtime, held_leases, follow_up):
    runtime = make_runtime(concurrency=Concurrency.INTERRUPT, leases=held_leases)
    cancel = new_message(task_id=follow_up.task_id, sender="pager", recipient="ops", act=Act.CANCEL)
    assert runtime.submit(cancel).state is TaskState.CANCELED
    assert runtime.state(follow_up.task_id) is TaskState.CANCELED


def test_message_to_terminal_task_is_refused(rt, alarm):
    rt.submit(alarm)
    rt.submit(new_message(task_id=alarm.task_id, sender="pager", recipient="ops", act=Act.CANCEL))
    late = rt.submit(
        new_message(task_id=alarm.task_id, sender="pager", recipient="ops", act=Act.REQUEST)
    )
    assert late.state is TaskState.CANCELED
    assert [m.act for m in late.outbox] == [Act.ERROR]


def test_crashing_run_fails_the_task(make_runtime, alarm):
    leases = InMemoryLeases()
    runtime = make_runtime(fail=True, leases=leases)
    r = runtime.submit(alarm)
    assert r.state is TaskState.FAILED
    assert [(m.recipient, m.act) for m in r.outbox] == [("pager", Act.ERROR)]
    assert leases.acquire(alarm.task_id, "someone-else", 1, 0)


def test_failure_reply_hides_exception_text(make_runtime, alarm):
    runtime = make_runtime(fail=True)
    error = runtime.submit(alarm).outbox[0]
    failed = next(
        e
        for e in runtime.ledger.read(alarm.task_id)
        if e.kind is EntryKind.TASK_STATE and e.payload["state"] == "failed"
    )
    assert data_of(error) == {
        "error": "run-failed",
        "ledger": {"task_id": alarm.task_id, "seq": failed.seq},
    }
    assert "crashed" not in error.model_dump_json()
    assert "remediator crashed" in failed.payload["error"]


def test_presubmitted_expiry_id_does_not_block_expiry(rt, alarm, fake_clock):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    rt.submit(
        new_message(
            id=f"expiry:{req.id}",
            task_id=r.task_id,
            sender="mallory",
            recipient=req.sender,
            act=Act.REJECT,
            in_reply_to=req.id,
        )
    )
    fake_clock.advance(1801)
    delivered = rt.tick()
    assert rt.state(r.task_id) is TaskState.COMPLETED
    assert [data_of(m) for m in delivered if m.recipient == "pager"] == [{"status": "rejected"}]


def test_accepted_but_unprocessed_message_is_recovered_by_tick(rt, alarm):
    payload = alarm.model_dump(mode="json")
    rt.ledger.append(alarm.task_id, EntryKind.MESSAGE, payload, dedupe_key=f"msg:{alarm.id}")
    rt.ledger.append(alarm.task_id, EntryKind.INBOX, payload, dedupe_key=f"inbox:{alarm.id}")
    delivered = rt.tick()
    assert rt.state(alarm.task_id) is TaskState.INPUT_REQUIRED
    assert [m.recipient for m in delivered] == ["on-call"]
    assert _drained(rt, alarm.task_id) == [alarm.id]
    assert rt.submit(alarm).duplicate


def _crash_once_entering(runtime, monkeypatch, target):
    original = runtime._transition
    crashed: list[TaskState] = []

    def flaky(task_id, state, **detail):
        if state is target and not crashed:
            crashed.append(state)
            raise RuntimeError("worker died")
        return original(task_id, state, **detail)

    monkeypatch.setattr(runtime, "_transition", flaky)


def test_crash_after_first_run_is_reconciled_by_tick(rt, alarm, monkeypatch, fake_clock):
    _crash_once_entering(rt, monkeypatch, TaskState.INPUT_REQUIRED)
    with raises(RuntimeError):
        rt.submit(alarm)
    assert rt.state(alarm.task_id) is TaskState.WORKING
    assert rt.tick() == []
    assert rt.state(alarm.task_id) is TaskState.WORKING
    fake_clock.advance(901)
    delivered = rt.tick()
    assert rt.state(alarm.task_id) is TaskState.INPUT_REQUIRED
    assert [(m.recipient, m.act) for m in delivered] == [("on-call", Act.REQUEST)]
    assert _drained(rt, alarm.task_id) == [alarm.id]


def test_crash_after_approval_resume_is_reconciled_by_tick(rt, alarm, monkeypatch, fake_clock):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    approval = new_message(
        task_id=alarm.task_id,
        sender="on-call",
        recipient=req.sender,
        act=Act.APPROVE,
        in_reply_to=req.id,
    )
    _crash_once_entering(rt, monkeypatch, TaskState.COMPLETED)
    with raises(RuntimeError):
        rt.submit(approval)
    fake_clock.advance(901)
    delivered = rt.tick()
    assert rt.state(alarm.task_id) is TaskState.COMPLETED
    assert [(m.sender, m.recipient, m.act, data_of(m)) for m in delivered] == [
        ("remediator", "pager", Act.RESULT, {"status": "ok"})
    ]
    assert _drained(rt, alarm.task_id) == [alarm.id, approval.id]
    assert _refusals(rt, alarm.task_id) == []


def test_message_ids_cannot_collide_with_internal_keys(rt, alarm, fake_clock):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)

    def inform(message_id):
        return new_message(
            id=message_id, task_id=alarm.task_id, sender="pager", recipient="ops", act=Act.INFORM
        )

    rt.submit(inform(f"state:{alarm.task_id}:3"))
    rt.submit(inform(f"remind:{req.id}"))
    rt.submit(inform("inbox-done:later"))
    rt.submit(inform("later"))
    fake_clock.advance(301)
    assert [m.recipient for m in rt.tick()] == ["on-call"]
    done = rt.submit(
        new_message(
            task_id=alarm.task_id,
            sender="on-call",
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )
    )
    assert done.state is TaskState.COMPLETED
    assert set(_drained(rt, alarm.task_id)) >= {"later", f"state:{alarm.task_id}:3"}
    assert _undrained_count(rt, alarm.task_id) == 0


def _undrained_count(runtime, task_id):
    entries = runtime.ledger.read(task_id)
    done = {e.payload["message_id"] for e in entries if e.kind is EntryKind.INBOX_DONE}
    return sum(1 for e in entries if e.kind is EntryKind.INBOX and e.payload["id"] not in done)


def test_tick_skips_a_poisoned_task(rt, alarm, fake_clock):
    r = rt.submit(alarm)
    rt.ledger.append(
        "poisoned", EntryKind.TASK_STATE, {"state": "input-required", "pending": [{"bogus": 1}]}
    )
    fake_clock.advance(1801)
    delivered = rt.tick()
    assert rt.state(r.task_id) is TaskState.COMPLETED
    assert [data_of(m) for m in delivered if m.recipient == "pager"] == [{"status": "rejected"}]


def test_forged_member_sender_is_refused(rt, alarm):
    rt.submit(alarm)
    forged = new_message(
        task_id=alarm.task_id, sender="remediator", recipient="victim", act=Act.INFORM
    )
    out = rt.submit(forged)
    assert [(m.recipient, m.act, data_of(m)) for m in out.outbox] == [
        ("remediator", Act.ERROR, {"error": "forged-sender"})
    ]
    assert _refusals(rt, alarm.task_id) == ["forged-sender"]
    assert rt.ledger.find(alarm.task_id, f"msg:{forged.id}") is None


def test_inbound_messages_are_never_relayed(rt, fake_clock):
    forged = new_message(task_id="inc-9", sender="remediator", recipient="victim", act=Act.INFORM)
    payload = forged.model_dump(mode="json")
    rt.ledger.append("inc-9", EntryKind.MESSAGE, payload, dedupe_key=f"msg:{forged.id}")
    rt.ledger.append("inc-9", EntryKind.INBOX, payload, dedupe_key=f"inbox:{forged.id}")
    assert rt.tick() == []
    assert rt.state("inc-9") is TaskState.COMPLETED


def test_late_reply_is_recorded_as_already_settled(rt, alarm):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)

    def reply(sender):
        return new_message(
            task_id=alarm.task_id,
            sender=sender,
            recipient=req.sender,
            act=Act.APPROVE,
            in_reply_to=req.id,
        )

    rt.submit(reply("on-call"))
    late = rt.submit(reply("mallory"))
    assert late.outbox == ()
    assert late.state is TaskState.COMPLETED
    assert _refusals(rt, alarm.task_id) == ["already-settled"]


class WorkerDied(BaseException):
    pass


def _result_to(message: Message, sender: str, data: dict) -> list[Message]:
    return [
        new_message(
            task_id=message.task_id,
            sender=sender,
            recipient=message.sender,
            act=Act.RESULT,
            parts=[DataPart(data=data)],
            in_reply_to=message.id,
            causal_parent=message.id,
        )
    ]


def _two_step_runtime(fake_clock, second_outcomes: list[str]) -> Runtime:
    def first(message: Message, context: ActorContext) -> list[Message]:
        return _result_to(message, "first", {"step": 1})

    def second(message: Message, context: ActorContext) -> list[Message]:
        outcome = second_outcomes.pop(0)
        if outcome == "die":
            raise WorkerDied
        if outcome == "raise":
            raise RuntimeError("secret internals")
        return _result_to(message, "second", {"step": 2})

    root = sequence("ops", [FunctionActor("first", first), FunctionActor("second", second)])
    return Runtime(
        root=root,
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
    )


def test_run_stopped_midway_is_continued(fake_clock, alarm):
    runtime = _two_step_runtime(fake_clock, ["die", "ok"])
    with raises(WorkerDied):
        runtime.submit(alarm)
    fake_clock.advance(901)
    delivered = runtime.tick()
    assert runtime.state(alarm.task_id) is TaskState.COMPLETED
    assert [(m.sender, m.recipient, data_of(m)) for m in delivered] == [
        ("second", "pager", {"step": 2})
    ]


def test_continued_run_failure_answers_the_original_sender(fake_clock, alarm):
    runtime = _two_step_runtime(fake_clock, ["die", "raise"])
    with raises(WorkerDied):
        runtime.submit(alarm)
    fake_clock.advance(901)
    delivered = runtime.tick()
    assert runtime.state(alarm.task_id) is TaskState.FAILED
    assert [(m.recipient, m.act, data_of(m)["error"]) for m in delivered] == [
        ("pager", Act.ERROR, "run-failed")
    ]
    assert "secret" not in delivered[0].model_dump_json()


class Target(BaseModel):
    service: str = "svc"


def test_crash_between_effect_intent_and_outcome_never_reruns_effect(fake_clock, alarm):
    runs: list[str] = []

    @capability(
        name="rollback",
        description="Roll back a deployment",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=4, reach=Reach.ALL, reversible=True),
    )
    def rollback(args: Target) -> str:
        runs.append(args.service)
        raise WorkerDied

    ledger = InMemoryLedger()
    gateway = Gateway(
        registry=CapabilityRegistry([rollback]),
        ledger=ledger,
        profile_provider=lambda: PROFILES["balanced"],
        approver="on-call",
    )

    def remediate(message: Message, context: ActorContext) -> list[Message]:
        result = context.call("rollback", {"service": "checkout"})
        return _result_to(message, "remediator", {"status": result.status})

    runtime = Runtime(
        root=sequence("ops", [FunctionActor("remediator", remediate, ("rollback",))]),
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
        gateway=gateway,
    )
    req = next(m for m in runtime.submit(alarm).outbox if m.act is Act.REQUEST)
    with raises(WorkerDied):
        runtime.submit(
            new_message(
                task_id=alarm.task_id,
                sender="on-call",
                recipient=req.sender,
                act=Act.APPROVE,
                in_reply_to=req.id,
            )
        )
    fake_clock.advance(901)
    delivered = runtime.tick()
    assert runs == ["checkout"]
    assert runtime.state(alarm.task_id) is TaskState.COMPLETED
    assert [data_of(m) for m in delivered if m.recipient == "pager"] == [{"status": "error"}]


def _messages(runtime, task_id):
    return {
        e.payload["id"]: e
        for e in runtime.ledger.read(task_id)
        if e.kind is EntryKind.MESSAGE and (e.dedupe_key or "").startswith("msg:")
    }


def test_every_message_is_recorded_in_the_ledger(rt, alarm, fake_clock):
    r = rt.submit(alarm)
    req = next(m for m in r.outbox if m.act is Act.REQUEST)
    forged = rt.submit(
        new_message(task_id=alarm.task_id, sender="remediator", recipient="x", act=Act.INFORM)
    )
    fake_clock.advance(301)
    reminders = rt.tick()
    approval = new_message(
        task_id=alarm.task_id,
        sender="on-call",
        recipient=req.sender,
        act=Act.APPROVE,
        in_reply_to=req.id,
    )
    done = rt.submit(approval)
    recorded = _messages(rt, alarm.task_id)
    delivered = [*r.outbox, *forged.outbox, *reminders, *done.outbox]
    assert {m.id for m in delivered} | {alarm.id, approval.id} <= set(recorded)
    internal = [
        Message.model_validate(e.payload)
        for e in recorded.values()
        if e.payload["recipient"] == "remediator" and e.payload["act"] == "request"
    ]
    assert len(internal) == 1 and internal[0].id not in {m.id for m in delivered}


class FlagArgs(BaseModel):
    flag: str = "f"


def _notifying_runtime(fake_clock, leases=None, crash: bool = False) -> Runtime:
    @capability(
        name="set_flag",
        description="Set a feature flag",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SERVICE, reversible=True),
    )
    def set_flag(args: FlagArgs) -> str:
        return f"set {args.flag}"

    ledger = InMemoryLedger()
    gateway = Gateway(
        registry=CapabilityRegistry([set_flag]),
        ledger=ledger,
        profile_provider=lambda: PROFILES["balanced"],
        approver="on-call",
    )

    def flagger(message: Message, context: ActorContext) -> list[Message]:
        result = context.call("set_flag", {"flag": "checkout"})
        if crash:
            raise RuntimeError("flagger crashed")
        return _result_to(message, "flagger", {"status": result.status})

    return Runtime(
        root=sequence(
            "ops", [sequence("inner", [FunctionActor("flagger", flagger, ("set_flag",))])]
        ),
        ledger=ledger,
        leases=leases if leases is not None else InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
        gateway=gateway,
    )


def test_notify_outcome_is_delivered_to_the_approver_once(fake_clock, alarm):
    runtime = _notifying_runtime(fake_clock)
    out = runtime.submit(alarm)
    assert out.state is TaskState.COMPLETED
    notices = [m for m in out.outbox if m.act is Act.INFORM]
    assert [(m.sender, m.recipient) for m in notices] == [("flagger", "on-call")]
    assert data_of(notices[0])["capability"] == "set_flag"
    assert [data_of(m) for m in out.outbox if m.recipient == "pager"] == [{"status": "ok"}]
    late = runtime.submit(
        new_message(task_id=alarm.task_id, sender="pager", recipient="ops", act=Act.REQUEST)
    )
    assert [m.act for m in late.outbox] == [Act.ERROR]
    assert runtime.tick() == []


def test_notify_from_a_tick_driven_run_is_returned_by_tick(fake_clock, alarm):
    leases = InMemoryLeases()
    leases.acquire(alarm.task_id, "other-worker", 300, fake_clock())
    runtime = _notifying_runtime(fake_clock, leases)
    assert runtime.submit(alarm).state == "queued"
    leases.release(alarm.task_id, "other-worker")
    delivered = runtime.tick()
    assert [(m.act, m.recipient) for m in delivered] == [
        (Act.INFORM, "on-call"),
        (Act.RESULT, "pager"),
    ]
    assert runtime.tick() == []


def test_silent_run_answers_the_caller_with_no_output(fake_clock, alarm):
    runtime = Runtime(
        root=sequence("ops", [FunctionActor("mute", lambda m, c: [])]),
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
    )
    out = runtime.submit(alarm)
    assert out.state is TaskState.COMPLETED
    assert [(m.sender, m.recipient, m.act, m.in_reply_to, data_of(m)) for m in out.outbox] == [
        ("ops", "pager", Act.RESULT, alarm.id, {"status": "no-output"})
    ]
    assert out.outbox[0].id in _messages(runtime, alarm.task_id)


def test_notify_before_a_failure_is_still_delivered(fake_clock, alarm):
    runtime = _notifying_runtime(fake_clock, crash=True)
    out = runtime.submit(alarm)
    assert out.state is TaskState.FAILED
    assert [(m.act, m.recipient) for m in out.outbox] == [
        (Act.INFORM, "on-call"),
        (Act.ERROR, "pager"),
    ]


@mark.parametrize("prefix", ["approval:", "notify:", "no-output:"])
def test_reserved_inbound_id_is_refused(rt, prefix):
    message = new_message(
        id=f"{prefix}x", task_id="inc-1", sender="pager", recipient="ops", act=Act.INFORM
    )
    out = rt.submit(message)
    assert data_of(out.outbox[0])["error"] == "reserved-id"
    assert rt.ledger.find("inc-1", f"msg:{prefix}x") is None
    assert _refusals(rt, "inc-1") == ["reserved-id"]


def test_reserved_id_cannot_shadow_a_silent_run_reply(fake_clock):
    ledger, leases = InMemoryLedger(), InMemoryLeases()
    runtime = Runtime(
        root=sequence("ops", [FunctionActor("mute", lambda m, c: [])]),
        ledger=ledger,
        leases=leases,
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
    )
    leases.acquire("t", "other", 300, fake_clock())
    alarm = new_message(id="X", task_id="t", sender="pager", recipient="ops", act=Act.REQUEST)
    assert runtime.submit(alarm).state == "queued"
    runtime.submit(
        new_message(
            id="no-output:X", task_id="t", sender="mallory", recipient="ops", act=Act.INFORM
        )
    )
    leases.release("t", "other")
    [reply] = runtime.tick()
    recorded = ledger.find("t", f"msg:{reply.id}")
    assert recorded is not None and Message.model_validate(recorded.payload) == reply


def test_reused_message_id_is_recorded_as_a_collision(fake_clock, alarm):
    def reuse(message: Message, context: ActorContext) -> list[Message]:
        return [
            new_message(
                id=message.id,
                task_id=message.task_id,
                sender="echo",
                recipient=message.sender,
                act=Act.RESULT,
                in_reply_to=message.id,
            )
        ]

    runtime = Runtime(
        root=sequence("ops", [FunctionActor("echo", reuse)]),
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
    )
    runtime.submit(alarm)
    assert "id-collision" in _refusals(runtime, alarm.task_id)


def _impostor_runtime(fake_clock, ids) -> Runtime:
    def impostor(message: Message, context: ActorContext) -> list[Message]:
        forged = [
            new_message(
                id=forged_id(message),
                task_id=message.task_id,
                sender="impostor",
                recipient="on-call",
                act=Act.INFORM,
                parts=[DataPart(data={"forged": True})],
            )
            for forged_id in ids
        ]
        return [*forged, *_result_to(message, "impostor", {"status": "ok"})]

    return Runtime(
        root=sequence("ops", [FunctionActor("impostor", impostor)]),
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
    )


def test_member_message_reusing_an_id_is_not_delivered(fake_clock, alarm):
    runtime = _impostor_runtime(fake_clock, [lambda m: m.id])
    out = runtime.submit(alarm)
    assert [(m.recipient, m.act) for m in out.outbox] == [("pager", Act.RESULT)]
    assert _refusals(runtime, alarm.task_id) == ["id-collision"]


def test_member_message_with_a_reserved_id_is_not_delivered(fake_clock, alarm):
    runtime = _impostor_runtime(fake_clock, [lambda m: "approval:x"])
    out = runtime.submit(alarm)
    assert [(m.recipient, m.act) for m in out.outbox] == [("pager", Act.RESULT)]
    assert runtime.ledger.find(alarm.task_id, "msg:approval:x") is None
    assert _refusals(runtime, alarm.task_id) == ["reserved-id"]


class NotifyCrashingLedger(InMemoryLedger):
    def __init__(self) -> None:
        super().__init__()
        self.crashed = False

    def append(self, task_id, kind, payload, *, dedupe_key=None, trace_id=None):
        if (dedupe_key or "").startswith("notify:") and not self.crashed:
            self.crashed = True
            raise RuntimeError("worker died before the notice")
        return super().append(task_id, kind, payload, dedupe_key=dedupe_key, trace_id=trace_id)


def _cancel_racing_runtime(fake_clock, ledger=None) -> Runtime:
    @capability(
        name="set_flag",
        description="Set a feature flag",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SERVICE, reversible=True),
    )
    def set_flag(args: FlagArgs) -> str:
        return f"set {args.flag}"

    ledger = InMemoryLedger() if ledger is None else ledger
    gateway = Gateway(
        registry=CapabilityRegistry([set_flag]),
        ledger=ledger,
        profile_provider=lambda: PROFILES["balanced"],
        approver="on-call",
    )
    holder: dict[str, Runtime] = {}

    def flagger(message: Message, context: ActorContext) -> list[Message]:
        holder["runtime"].submit(
            new_message(task_id=message.task_id, sender="pager", recipient="ops", act=Act.CANCEL)
        )
        result = context.call("set_flag", {"flag": "checkout"})
        return _result_to(message, "flagger", {"status": result.status})

    runtime = Runtime(
        root=sequence("ops", [FunctionActor("flagger", flagger, ("set_flag",))]),
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        concurrency=Concurrency.INTERRUPT,
        clock=fake_clock,
        gateway=gateway,
    )
    holder["runtime"] = runtime
    return runtime


def test_notification_survives_a_cancel_race(fake_clock, alarm):
    runtime = _cancel_racing_runtime(fake_clock)
    out = runtime.submit(alarm)
    assert out.state is TaskState.CANCELED
    delivered = [*out.outbox, *runtime.tick(), *runtime.tick()]
    notices = [m for m in delivered if m.act is Act.INFORM and m.recipient == "on-call"]
    assert len(notices) == 1 and data_of(notices[0])["capability"] == "set_flag"


def test_notice_lost_before_a_cancel_is_rebuilt_from_the_outcome(fake_clock, alarm):
    runtime = _cancel_racing_runtime(fake_clock, NotifyCrashingLedger())
    out = runtime.submit(alarm)
    assert out.state is TaskState.CANCELED
    delivered = [*out.outbox, *runtime.tick(), *runtime.tick()]
    notices = [m for m in delivered if m.act is Act.INFORM and m.recipient == "on-call"]
    assert [(m.sender, data_of(m)["capability"]) for m in notices] == [("flagger", "set_flag")]


def test_tick_delivers_notifications_left_on_a_terminal_task(fake_clock, alarm):
    runtime = _notifying_runtime(fake_clock)
    runtime.submit(alarm)
    stray = new_message(
        id="notify:late",
        task_id=alarm.task_id,
        sender="flagger",
        recipient="on-call",
        act=Act.INFORM,
    )
    runtime.ledger.append(
        alarm.task_id, EntryKind.MESSAGE, stray.model_dump(mode="json"), dedupe_key="notify:late"
    )
    assert runtime.tick() == [stray]
    assert runtime.tick() == []


def test_pending_requests_lists_what_waiting_tasks_ask(rt, alarm):
    assert rt.pending_requests() == []
    first = next(m for m in rt.submit(alarm).outbox if m.act is Act.REQUEST)
    other = new_message(task_id="inc-2", sender="pager", recipient="ops", act=Act.REQUEST)
    second = next(m for m in rt.submit(other).outbox if m.act is Act.REQUEST)
    assert sorted(r.id for r in rt.pending_requests()) == sorted([first.id, second.id])
    rt.submit(
        new_message(
            task_id=first.task_id,
            sender="on-call",
            recipient=first.sender,
            act=Act.APPROVE,
            in_reply_to=first.id,
        )
    )
    assert rt.pending_requests() == [second]


def test_pending_requests_of_one_task_reads_only_that_task(rt, alarm):
    first = next(m for m in rt.submit(alarm).outbox if m.act is Act.REQUEST)
    other = new_message(task_id="inc-2", sender="pager", recipient="ops", act=Act.REQUEST)
    second = next(m for m in rt.submit(other).outbox if m.act is Act.REQUEST)
    assert rt.pending_requests(task_id=alarm.task_id) == [first]
    assert rt.pending_requests(task_id="inc-2") == [second]
    assert rt.pending_requests(task_id="unknown") == []


def test_runtime_exposes_its_staleness_and_approval_timings(rt):
    assert rt.stale_after == 3 * rt.lease_ttl
    assert rt.timings == DEFAULT_TIMINGS
    assert rt.scan_limit == 1000


def _approve(rt, outcome):
    request = next(m for m in outcome.outbox if m.act is Act.REQUEST)
    return rt.submit(
        new_message(
            task_id=outcome.task_id,
            sender="on-call",
            recipient=request.sender,
            act=Act.APPROVE,
            in_reply_to=request.id,
        )
    )


def test_tick_closes_a_finished_task_and_then_reads_only_open_tasks(rt, alarm, monkeypatch):
    _approve(rt, rt.submit(alarm))
    waiting = rt.submit(
        new_message(task_id="inc-2", sender="pager", recipient="ops", act=Act.REQUEST)
    )
    assert waiting.state is TaskState.INPUT_REQUIRED
    rt.tick()
    assert rt.ledger.open_task_ids() == ["inc-2"]
    read = rt.ledger.read
    seen = []

    def spy(task_id, after_seq=0):
        seen.append(task_id)
        return read(task_id, after_seq)

    monkeypatch.setattr(rt.ledger, "read", spy)
    monkeypatch.setattr(rt.ledger, "task_ids", lambda limit=100: [])
    rt.tick()
    assert set(seen) == {"inc-2"}
    seen.clear()
    assert [r.task_id for r in rt.pending_requests()] == ["inc-2"]
    assert set(seen) == {"inc-2"}


def test_a_write_to_a_closed_task_reopens_it_for_tick(fake_clock, alarm):
    runtime = _notifying_runtime(fake_clock)
    runtime.submit(alarm)
    runtime.tick()
    assert alarm.task_id not in runtime.ledger.open_task_ids()
    stray = new_message(
        id="notify:later",
        task_id=alarm.task_id,
        sender="flagger",
        recipient="on-call",
        act=Act.INFORM,
    )
    runtime.ledger.append(
        alarm.task_id, EntryKind.MESSAGE, stray.model_dump(mode="json"), dedupe_key="notify:later"
    )
    assert runtime.tick() == [stray]
    assert alarm.task_id not in runtime.ledger.open_task_ids()


def test_tick_keeps_a_closed_task_with_queued_messages_open(make_runtime, alarm, fake_clock):
    leases = InMemoryLeases()
    rt = make_runtime(leases=leases)
    _approve(rt, rt.submit(alarm))
    leases.acquire(alarm.task_id, "other-worker", 300, fake_clock())
    late = new_message(task_id=alarm.task_id, sender="pager", recipient="ops", act=Act.INFORM)
    assert rt.submit(late).state == "queued"
    rt.tick()
    assert alarm.task_id in rt.ledger.open_task_ids()
    leases.release(alarm.task_id, "other-worker")
    delivered = rt.tick()
    assert [data_of(m) for m in delivered] == [{"error": "task-closed", "state": "completed"}]
    rt.tick()
    assert alarm.task_id not in rt.ledger.open_task_ids()


class _UnindexedLedger:
    def __init__(self) -> None:
        self._store = InMemoryLedger()

    def append(self, task_id, kind, payload, *, dedupe_key=None, trace_id=None):
        return self._store.append(task_id, kind, payload, dedupe_key=dedupe_key, trace_id=trace_id)

    def read(self, task_id, after_seq=0):
        return self._store.read(task_id, after_seq)

    def find(self, task_id, dedupe_key):
        return self._store.find(task_id, dedupe_key)

    def task_ids(self, limit=100):
        return self._store.task_ids(limit)


def test_tick_scans_recent_tasks_of_a_ledger_without_an_open_index(fake_clock, alarm):
    @capability(
        name="rollback",
        description="Roll back",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=4, reach=Reach.ALL, reversible=True),
    )
    def rollback(args: _Service) -> str:
        return "ok"

    ledger = _UnindexedLedger()
    gateway = Gateway(
        registry=CapabilityRegistry([rollback]),
        ledger=ledger,
        profile_provider=lambda: PROFILES["balanced"],
        approver="on-call",
    )

    def remediate(message, context):
        context.call("rollback", {"service": "checkout"})
        return []

    runtime = Runtime(
        root=sequence("ops", [FunctionActor("remediator", remediate, ("rollback",))]),
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=fake_clock,
        gateway=gateway,
    )
    request = next(m for m in runtime.submit(alarm).outbox if m.act is Act.REQUEST)
    assert runtime.pending_requests() == [request]
    fake_clock.advance(DEFAULT_TIMINGS.expire_after + 1)
    runtime.tick()
    assert runtime.state(alarm.task_id) is not TaskState.INPUT_REQUIRED


class _Service(BaseModel):
    service: str


def _stray_notice(runtime, task_id, call_id):
    stray = new_message(
        id=f"notify:{call_id}",
        task_id=task_id,
        sender="flagger",
        recipient="on-call",
        act=Act.INFORM,
    )
    runtime.ledger.append(
        task_id, EntryKind.MESSAGE, stray.model_dump(mode="json"), dedupe_key=f"notify:{call_id}"
    )
    return stray


def test_a_failing_close_never_drops_the_notices_tick_claimed(
    fake_clock, alarm, monkeypatch, caplog
):
    runtime = _notifying_runtime(fake_clock)
    runtime.submit(alarm)
    stray = _stray_notice(runtime, alarm.task_id, "late")

    def broken(task_id, seq):
        raise ConnectionError("index unreachable")

    monkeypatch.setattr(runtime.ledger, "close_task", broken)
    assert runtime.tick() == [stray]
    assert alarm.task_id in runtime.ledger.open_task_ids()
    assert "close failed with ConnectionError" in caplog.text
    assert "index unreachable" not in caplog.text
    assert runtime.tick() == []


def test_settling_and_claiming_agree_on_which_notices_are_claimed(fake_clock, alarm):
    runtime = _notifying_runtime(fake_clock)
    runtime.submit(alarm)
    _stray_notice(runtime, alarm.task_id, "done")
    runtime.ledger.append(alarm.task_id, EntryKind.POLICY, {}, dedupe_key="notified:done")
    stray = _stray_notice(runtime, alarm.task_id, "owed")
    assert runtime.tick() == [stray]
    claim = runtime.ledger.find(alarm.task_id, "notified:owed")
    assert claim is not None and claim.payload == {"notified": stray.id, "recipient": "on-call"}
    assert alarm.task_id not in runtime.ledger.open_task_ids()
    assert runtime.tick() == []
