from collections.abc import Callable, Iterable
from enum import StrEnum
from logging import getLogger
from time import time
from typing import Any, Literal, NamedTuple
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, ValidationError

from primitives.actors import Actor
from primitives.composition import compile_root, names_of
from primitives.gateway import ApprovalRequest, Gateway
from primitives.leases import LeaseStore
from primitives.ledger import (
    EntryKind,
    LedgerEntry,
    LedgerStore,
    TracedLedger,
    close_task,
    open_task_ids,
)
from primitives.messages import (
    NO_OUTPUT_PREFIX,
    NOTIFY_PREFIX,
    Act,
    DataPart,
    Message,
    new_message,
    reserved_id,
)
from primitives.tasks import TERMINAL, TaskState, can_transition
from primitives.watchdog import Watchdog

EXPIRY = "policy:expiry"

_QUEUED = "queued"

_REPLIES = frozenset({Act.APPROVE, Act.REJECT})

_MAX_TRANSITION_ATTEMPTS = 100

_log = getLogger(__name__)


class Concurrency(StrEnum):
    """What the runtime does with a message for a task another worker is driving.

    ENQUEUE defers it until the task is free, REJECT answers it with an error without
    accepting it, and INTERRUPT applies a cancel at once while deferring everything else
    like ENQUEUE.
    """

    ENQUEUE = "enqueue"
    REJECT = "reject"
    INTERRUPT = "interrupt"


class ApprovalTimings(BaseModel, frozen=True):
    """Seconds after a request starts waiting before its approver is reminded and it expires."""

    remind_after: float = 300
    expire_after: float = 1800


DEFAULT_TIMINGS = ApprovalTimings()


class SubmitResult(BaseModel, frozen=True):
    """What submitting a message did to its task and the messages the caller must deliver.

    state is "queued" when the message was accepted but deferred; duplicate marks a message
    the runtime had already accepted, for which no work was done.
    """

    task_id: str
    state: TaskState | Literal["queued"]
    outbox: tuple[Message, ...]
    duplicate: bool = False


class _Pending(NamedTuple):
    interrupt_id: str
    request: Message | None


class Runtime:
    """Single entry point that drives tasks from inbound messages to delivered outcomes.

    Every port hands messages to submit. The runtime accepts each message id at most once,
    queues it durably in the task's inbox, lets only one worker at a time drive a task
    through a lease, processes the inbox in arrival order by running or resuming the root
    actor's durable graph on the task's thread, keeps the task lifecycle in the ledger, and
    returns the messages addressed outside the root, including approval requests and the
    gateway's notifications, for the port to deliver. Every message it accepts, relays or
    emits is recorded in the ledger under msg:{id}, so timelines are projections of the
    ledger; a message a member produces under a reserved id, or under the id of a different
    recorded message, is refused and never delivered. Each gateway notification is claimed
    exactly once, whatever state the run that caused it ends in, through its own
    notified:{call_id} record; delivery to the port is at-most-once across crashes. tick enforces
    approval reminders and expiry, recovers messages that were accepted but never processed
    and delivers notifications a finished task still owes.

    The clock defaults to wall time so persisted timestamps are comparable across
    processes; it is used only for timeout arithmetic, never for ordering, which follows
    the ledger's seq. When the ledger keeps an OpenTaskIndex, tick and pending_requests visit
    only open tasks, and tick closes a task once it is finished or has no lifecycle and owes
    nothing; any later write reopens it. lease_ttl must exceed the longest single run,
    because the lease is renewed only between messages; a task left working longer than
    stale_after (three lease_ttl by default) is presumed abandoned by a crashed worker and
    reconciled.
    When trace_id is given, every entry the runtime appends carries the trace it returns;
    pass the same provider to the Gateway so its records carry it too.
    """

    def __init__(
        self,
        *,
        root: Actor,
        ledger: LedgerStore,
        leases: LeaseStore,
        checkpointer: BaseCheckpointSaver,
        concurrency: Concurrency = Concurrency.ENQUEUE,
        timings: ApprovalTimings = DEFAULT_TIMINGS,
        clock: Callable[[], float] = time,
        holder: str = "runtime",
        gateway: Gateway | None = None,
        watchdog: Watchdog | None = None,
        recursion_limit: int = 200,
        lease_ttl: float = 300,
        scan_limit: int = 1000,
        stale_after: float | None = None,
        trace_id: Callable[[], str | None] | None = None,
    ) -> None:
        self._root = root
        self._ledger = ledger if trace_id is None else TracedLedger(ledger, trace_id)
        self._leases = leases
        self._concurrency = concurrency
        self._timings = timings
        self._clock = clock
        self._holder = holder
        self._recursion_limit = recursion_limit
        self._lease_ttl = lease_ttl
        self._scan_limit = scan_limit
        self._stale_after = 3 * lease_ttl if stale_after is None else stale_after
        self._members = names_of(root)
        self._gateway = gateway
        self._graph = compile_root(root, checkpointer, gateway=gateway, watchdog=watchdog)

    @property
    def lease_ttl(self) -> float:
        """Seconds one worker may drive a task before another may take its lease over."""
        return self._lease_ttl

    @property
    def stale_after(self) -> float:
        """Seconds a task may stay working before it is presumed abandoned by a crashed worker."""
        return self._stale_after

    @property
    def scan_limit(self) -> int:
        """How many of the most recently written open tasks tick and pending_requests look at."""
        return self._scan_limit

    @property
    def timings(self) -> ApprovalTimings:
        """When a waiting approval request is reminded of and when it expires."""
        return self._timings

    @property
    def ledger(self) -> LedgerStore:
        """Ledger holding every task's messages, lifecycle and policy records."""
        return self._ledger

    def submit(self, message: Message) -> SubmitResult:
        """Accept one message for its task and return the task's state and what to deliver.

        A message whose id lies in the namespace the core mints ids in is refused as
        reserved. A message id already accepted is ignored. A message claiming to come from an
        actor inside the root is refused as forged, unless it is that actor's reply to a request
        the task waits on, such as a human's answer. A message refused because its task is busy
        is not accepted, so it may be retried with the same id. An accepted message joins
        the task's inbox behind any backlog, and the inbox is processed in order; a message
        for a task waiting on a request that it does not answer stays queued until the task
        resumes. The outbox gathers what every processed message produced.
        """
        task_id = message.task_id
        if reserved_id(message.id):
            return self._refuse_inbound(message, "reserved-id")
        if self._ledger.find(task_id, _message_key(message.id)) is not None:
            return self._duplicate(task_id)
        if self._forged(message):
            return self._refuse_inbound(message, "forged-sender")
        holder = f"{self._holder}:{uuid4().hex}"
        if not self._leases.acquire(task_id, holder, self._lease_ttl, self._clock()):
            return self._busy(message)
        try:
            if not self._accept(message):
                return self._duplicate(task_id)
            outbox = self._drain(task_id, holder)
        finally:
            self._leases.release(task_id, holder)
        return self._result(message, outbox)

    def state(self, task_id: str) -> TaskState:
        """Current lifecycle state of a task; KeyError when the task was never submitted."""
        current = self._current(task_id)
        if current is None:
            raise KeyError(task_id)
        return current

    def pending_requests(self, task_id: str | None = None) -> list[Message]:
        """Every request a task now waits on, across the most recently written open tasks.

        Only tasks in input-required count, so a request already answered, expired or left
        behind by a closed task is never listed. The scan covers the same scan_limit most
        recently written open tasks that tick enforces approval timings on; given task_id,
        only that task is read, however long ago it was written.
        """
        scanned = (
            [task_id] if task_id is not None else open_task_ids(self._ledger, self._scan_limit)
        )
        requests: list[Message] = []
        for scanned_id in scanned:
            entries = self._ledger.read(scanned_id)
            if _latest_state(entries) is TaskState.INPUT_REQUIRED:
                requests.extend(request for request, _ in _waiting_requests(entries))
        return requests

    def tick(self, now: float | None = None) -> list[Message]:
        """Enforce approval timings and process stranded inbox messages, returning what to deliver.

        For every task waiting on input, each pending request is reminded once to its
        recipient after remind_after seconds and, after expire_after seconds, answered with a
        reject on the approver's behalf, recorded as a policy:expiry decision; expiry means
        deny, and is retried on every tick until the task leaves input-required. Waiting time
        runs from when the request first appeared, so invalid replies do not postpone it.
        Tasks whose inbox holds unprocessed messages, or that were left working by a crashed
        worker, are drained and reconciled when their lease is free. Notifications a task in a
        terminal state has not delivered yet are delivered. A task that cannot be
        handled is logged and skipped, so it never holds up the others. A task left finished,
        or without a lifecycle, that owes nothing more is closed in the ledger's open-task
        index, so later ticks skip it until it is written again. Time comes from the runtime
        clock unless now is given.
        """
        moment = self._clock() if now is None else now
        delivered: list[Message] = []
        for task_id in open_task_ids(self._ledger, self._scan_limit):
            try:
                delivered.extend(self._tick_task(task_id, moment))
            except Exception:
                _log.exception("tick failed for task %s", task_id)
        return delivered

    def _tick_task(self, task_id: str, now: float) -> list[Message]:
        delivered: list[Message] = []
        entries = self._ledger.read(task_id)
        state = _latest_state(entries)
        if state is TaskState.INPUT_REQUIRED:
            delivered.extend(self._enforce(task_id, entries, now))
        if state in TERMINAL:
            delivered.extend(self._claim_notices(task_id))
        if state is TaskState.WORKING:
            if self._stale(entries, now):
                delivered.extend(self._sweep(task_id, now))
        elif self._undrained(task_id):
            delivered.extend(self._sweep(task_id, now))
        if state is None or state in TERMINAL:
            self._close_if_settled(task_id)
        return delivered

    def _close_if_settled(self, task_id: str) -> None:
        """Close the task in the open-task index when it is done and owes nothing.

        The task is read afresh, so whatever this tick wrote counts, and closed at the last
        seq read, so a write racing the close keeps it open. A failed close is logged by type
        and leaves the task open, so it never costs the tick what it already claimed.
        """
        entries = self._ledger.read(task_id)
        if not entries:
            return
        state = _latest_state(entries)
        if state is not None and state not in TERMINAL:
            return
        if _undrained_in(entries) or _unclaimed_notices(entries):
            return
        try:
            close_task(self._ledger, task_id, entries[-1].seq)
        except Exception as error:
            _log.warning("task %s stays open: close failed with %s", task_id, type(error).__name__)

    def _stale(self, entries: list[LedgerEntry], now: float) -> bool:
        """Whether the task has been working longer than a live run may take."""
        working = [e for e in entries if e.kind is EntryKind.TASK_STATE]
        return bool(working) and now - working[-1].payload["at"] >= self._stale_after

    def _forged(self, message: Message) -> bool:
        """Whether an inbound message impersonates an actor inside the root.

        The only member that may speak from outside is one answering a request addressed to
        it that the task currently waits on, as a human actor does.
        """
        if message.sender not in self._members:
            return False
        return not any(
            waiting.id == message.in_reply_to and waiting.recipient == message.sender
            for waiting, _ in _waiting_requests(self._ledger.read(message.task_id))
        )

    def _refuse_inbound(self, message: Message, reason: str) -> SubmitResult:
        """Answer an inbound message with an error without accepting it, recording the refusal."""
        task_id = message.task_id
        self._ledger.append(
            task_id,
            EntryKind.POLICY,
            {"refusal": reason, "message": message.id, "from": message.sender},
            dedupe_key=f"msg-refusal:{message.id}",
        )
        state = self._current(task_id) or TaskState.SUBMITTED
        refusal = self._error(message, {"error": reason})
        return SubmitResult(task_id=task_id, state=state, outbox=(refusal,))

    def _accept(self, message: Message) -> bool:
        """Record the message once and queue it in its task's inbox; False if already accepted."""
        task_id = message.task_id
        recorded = self._ledger.append(
            task_id,
            EntryKind.MESSAGE,
            message.model_dump(mode="json"),
            dedupe_key=_message_key(message.id),
        )
        if recorded is None:
            return False
        self._transition(task_id, TaskState.SUBMITTED)
        self._ledger.append(
            task_id,
            EntryKind.INBOX,
            message.model_dump(mode="json"),
            dedupe_key=f"inbox:{message.id}",
        )
        return True

    def _busy(self, message: Message) -> SubmitResult:
        task_id = message.task_id
        current = self._current(task_id) or TaskState.SUBMITTED
        if self._concurrency is Concurrency.REJECT:
            refusal = self._error(message, {"error": "busy"})
            return SubmitResult(task_id=task_id, state=current, outbox=(refusal,))
        if self._concurrency is Concurrency.INTERRUPT and message.act is Act.CANCEL:
            recorded = self._ledger.append(
                task_id,
                EntryKind.MESSAGE,
                message.model_dump(mode="json"),
                dedupe_key=_message_key(message.id),
            )
            if recorded is None:
                return self._duplicate(task_id)
            state = self._transition(task_id, TaskState.CANCELED)
            return SubmitResult(task_id=task_id, state=state, outbox=())
        if not self._accept(message):
            return self._duplicate(task_id)
        return SubmitResult(task_id=task_id, state=_QUEUED, outbox=())

    def _drain(self, task_id: str, holder: str, now: float | None = None) -> list[Message]:
        """Process the task's inbox in arrival order while holding its lease.

        A task found working is reconciled first when its run is stale; while it is not,
        a run may still be live elsewhere, so nothing is processed and the inbox waits. A
        message that must wait for the task to resume is skipped and kept; passes repeat
        while some message settles, so a reply that resumes the task lets the messages
        waiting behind it proceed. Each settled message is marked done exactly once.
        """
        outbox: list[Message] = []
        entries = self._ledger.read(task_id)
        if _latest_state(entries) is TaskState.WORKING:
            if not self._stale(entries, self._clock() if now is None else now):
                return outbox
            self._reconcile(task_id, outbox)
        progressed = True
        while progressed:
            progressed = False
            for message in self._undrained(task_id):
                if not self._leases.acquire(task_id, holder, self._lease_ttl, self._clock()):
                    return outbox
                if self._process(message, outbox) == _QUEUED:
                    continue
                self._ledger.append(
                    task_id,
                    EntryKind.INBOX_DONE,
                    {"message_id": message.id},
                    dedupe_key=f"inbox-done:{message.id}",
                )
                progressed = True
        return outbox

    def _process(self, message: Message, outbox: list[Message]) -> TaskState | Literal["queued"]:
        """Apply one message to its task while holding the lease.

        A message the task's thread already holds, or a reply to a request the thread has
        already moved past, was applied before a crash and only settles. Returns "queued"
        when the task is waiting on a request and the message, not being an approval reply,
        must wait for it to resume. An approve or reject that answers no request is refused.
        """
        task_id = message.task_id
        current = self._current(task_id) or TaskState.SUBMITTED
        config = self._config(task_id)
        snapshot = self._graph.get_state(config)
        pending = _pending(snapshot)
        match = next(
            (p for p in pending if p.request is not None and p.request.id == message.in_reply_to),
            None,
        )
        if self._applied(message, snapshot, match):
            return current
        if current in TERMINAL:
            outbox.append(self._error(message, {"error": "task-closed", "state": current.value}))
            return current
        if message.act is Act.CANCEL:
            return self._transition(task_id, TaskState.CANCELED)
        if match is None and message.act in _REPLIES:
            return self._refuse(message, current, outbox)
        if match is not None:
            payload: Any = Command(resume={match.interrupt_id: message})
        elif pending:
            return _QUEUED
        elif snapshot.values:
            payload = {"task_id": task_id, "inbox": [message]}
        else:
            payload = {"task_id": task_id, "inbox": [message], "facts": {}}
        asked = {p.request.id for p in pending if p.request is not None}
        return self._run(task_id, payload, asked, message, outbox)

    def _applied(self, message: Message, snapshot: StateSnapshot, match: _Pending | None) -> bool:
        """Whether the message needs no further processing because its request was settled.

        A message the thread holds took effect before a crash. A reply to a request the task
        once waited on but no longer does either resumed it before a crash, as the gateway's
        recorded reply shows, or came late or from the wrong sender, which is recorded as an
        already-settled refusal.
        """
        if any(known.id == message.id for known in snapshot.values.get("inbox", ())):
            return True
        if message.act not in _REPLIES or match is not None:
            return False
        entries = self._ledger.read(message.task_id)
        if message.in_reply_to not in _ever_requested(entries):
            return False
        accepted = any(
            entry.kind is EntryKind.MESSAGE
            and (entry.dedupe_key or "").startswith("reply:")
            and entry.payload.get("id") == message.id
            for entry in entries
        )
        if not accepted:
            self._ledger.append(
                message.task_id,
                EntryKind.POLICY,
                {
                    "refusal": "already-settled",
                    "message": message.id,
                    "from": message.sender,
                    "in_reply_to": message.in_reply_to,
                },
                dedupe_key=f"msg-refusal:{message.id}",
            )
        return True

    def _run(
        self,
        task_id: str,
        payload: Any,
        asked: set[str],
        message: Message | None,
        outbox: list[Message],
    ) -> TaskState:
        """Run the task's graph on payload and settle the task from where it stopped."""
        self._transition(
            task_id, TaskState.WORKING, message=message.id if message is not None else None
        )
        try:
            self._graph.invoke(payload, self._config(task_id))
        except GraphBubbleUp:
            raise
        except Exception as exc:
            return self._fail(task_id, message, exc, outbox)
        return self._settle(task_id, asked, outbox)

    def _settle(self, task_id: str, asked: set[str], outbox: list[Message]) -> TaskState:
        """Record the state the checkpoint shows and collect what the task has yet to deliver.

        A paused thread makes the task input-required and its requests not in asked are
        delivered; a finished thread completes it. Messages members addressed outside the
        root since the last settled state are delivered, tracked by the thread's inbox size;
        no message that entered through the task's inbox, nor one refused when recorded, is
        ever relayed. Notifications nobody claimed yet are delivered whatever state the task
        reaches, even one a cancel closed meanwhile. A completed activation that never
        answered its caller answers with a no-output result. Every message of the thread and
        every request is recorded in the ledger.
        """
        snapshot = self._graph.get_state(self._config(task_id))
        waiting = _pending(snapshot)
        requests = [p.request for p in waiting if p.request is not None]
        inbox = list(snapshot.values.get("inbox", ()))
        entries = self._ledger.read(task_id)
        delivered = _delivered_size(entries)
        refused = self._record_thread(task_id, inbox[delivered:])
        for request in requests:
            self._emit(request)
        outbox.extend(self._claim_notices(task_id))
        entries = self._ledger.read(task_id)
        inbound = {e.payload["id"] for e in entries if e.kind is EntryKind.INBOX}
        target = TaskState.INPUT_REQUIRED if waiting else TaskState.COMPLETED
        state = self._transition(
            task_id,
            target,
            pending=[r.model_dump(mode="json") for r in requests],
            inbox_size=len(inbox),
        )
        if state is target:
            outbox.extend(
                produced
                for produced in inbox[delivered:]
                if produced.id not in inbound
                and produced not in refused
                and produced.sender in self._members
                and produced.recipient not in self._members
            )
            outbox.extend(r for r in requests if r.id not in asked)
            if target is TaskState.COMPLETED:
                outbox.extend(self._unanswered(inbox))
        return state

    def _unanswered(self, inbox: list[Message]) -> list[Message]:
        """A no-output result for the root's latest activation if nothing answered its caller."""
        index = next(
            (
                i
                for i in range(len(inbox) - 1, -1, -1)
                if inbox[i].recipient == self._root.name and inbox[i].sender not in self._members
            ),
            None,
        )
        if index is None:
            return []
        activation = inbox[index]
        if any(
            later.sender in self._members and later.recipient == activation.sender
            for later in inbox[index + 1 :]
        ):
            return []
        silence = new_message(
            id=f"{NO_OUTPUT_PREFIX}{uuid4().hex}",
            task_id=activation.task_id,
            sender=self._root.name,
            recipient=activation.sender,
            act=Act.RESULT,
            parts=[DataPart(data={"status": "no-output"})],
            in_reply_to=activation.id,
            causal_parent=activation.id,
        )
        return [self._emit(silence)]

    def _record_thread(self, task_id: str, messages: Iterable[Message]) -> list[Message]:
        """Record messages exchanged on the task's thread, each once, returning those refused.

        A message carrying a reserved id is refused as reserved-id without being recorded,
        and one reusing the id of a different recorded message is refused as id-collision;
        refused messages must never be delivered.
        """
        refused: list[Message] = []
        for message in messages:
            if reserved_id(message.id):
                self._refuse_record(message, "reserved-id")
                refused.append(message)
            elif not self._recorded(message):
                refused.append(message)
        return refused

    def _emit(self, message: Message) -> Message:
        """Record a message the runtime itself mints or relays in the ledger once and return it."""
        self._recorded(message)
        return message

    def _recorded(self, message: Message) -> bool:
        """Record the message under msg:{id} once; False when the id holds a different message.

        An id already recorded for a different message is never overwritten; the clash is
        recorded as an id-collision refusal instead.
        """
        payload = message.model_dump(mode="json")
        key = _message_key(message.id)
        if self._ledger.append(message.task_id, EntryKind.MESSAGE, payload, dedupe_key=key):
            return True
        existing = self._ledger.find(message.task_id, key)
        if existing is None or existing.payload == payload:
            return True
        self._refuse_record(message, "id-collision")
        return False

    def _refuse_record(self, message: Message, reason: str) -> None:
        """Record once that a message produced on the thread was refused for its id."""
        self._ledger.append(
            message.task_id,
            EntryKind.POLICY,
            {"refusal": reason, "message": message.id, "from": message.sender},
            dedupe_key=f"{reason}:{message.id}",
        )

    def _claim_notices(self, task_id: str) -> list[Message]:
        """Gateway notifications of the task nobody claimed yet, each claimed for delivery.

        Notices missing after a crash are first restored by the gateway from the recorded
        effect outcomes. A notice notify:{call_id} is claimed by recording notified:{call_id};
        the ledger's dedupe lets exactly one caller claim it, so concurrent settles and ticks
        never hand the same notice out twice. A claimed notice the port never received is not
        claimed again, so delivery is at-most-once across crashes.
        """
        if self._gateway is not None:
            self._gateway.restore_notices(task_id)
        notices: list[Message] = []
        for entry, marker in _unclaimed_notices(self._ledger.read(task_id)):
            notice = Message.model_validate(entry.payload)
            delivery = {"notified": notice.id, "recipient": notice.recipient}
            if self._ledger.append(task_id, EntryKind.POLICY, delivery, dedupe_key=marker):
                notices.append(notice)
        return notices

    def _reconcile(self, task_id: str, outbox: list[Message]) -> None:
        """Bring a task a crashed worker left working in line with its checkpoint.

        A thread stopped mid-run is continued, and a failure answers the message that
        started the run; otherwise the task settles from the checkpoint, re-delivering every
        pending request. A thread with no checkpoint is left for its queued message to
        start again.
        """
        snapshot = self._graph.get_state(self._config(task_id))
        if not snapshot.values:
            return
        if snapshot.next and not snapshot.interrupts:
            self._run(task_id, None, set(), self._running_message(task_id), outbox)
            return
        self._settle(task_id, set(), outbox)

    def _running_message(self, task_id: str) -> Message | None:
        """The message whose run the task's latest working state records, if still known."""
        working = [
            e
            for e in self._ledger.read(task_id)
            if e.kind is EntryKind.TASK_STATE and e.payload["state"] == TaskState.WORKING.value
        ]
        message_id = working[-1].payload.get("message") if working else None
        if message_id is None:
            return None
        entry = self._ledger.find(task_id, _message_key(message_id))
        return Message.model_validate(entry.payload) if entry is not None else None

    def _refuse(self, message: Message, current: TaskState, outbox: list[Message]) -> TaskState:
        """Reject an approval reply that answers no pending request, leaving the task as is."""
        self._ledger.append(
            message.task_id,
            EntryKind.POLICY,
            {
                "refusal": "no-pending-request",
                "message": message.id,
                "from": message.sender,
                "in_reply_to": message.in_reply_to,
            },
            dedupe_key=f"msg-refusal:{message.id}",
        )
        outbox.append(self._error(message, {"error": "no-pending-request"}))
        return current

    def _fail(
        self, task_id: str, message: Message | None, exc: Exception, outbox: list[Message]
    ) -> TaskState:
        """Fail the task, keeping the exception in the ledger and only a reference in the reply.

        Messages the run exchanged before failing are recorded, and notifications it caused
        are still delivered.
        """
        inbox = list(self._graph.get_state(self._config(task_id)).values.get("inbox", ()))
        self._record_thread(task_id, inbox[_delivered_size(self._ledger.read(task_id)) :])
        outbox.extend(self._claim_notices(task_id))
        state, entry = self._record(task_id, TaskState.FAILED, error=f"{type(exc).__name__}: {exc}")
        if message is not None:
            data: dict[str, Any] = {"error": "run-failed"}
            if entry is not None:
                data["ledger"] = {"task_id": task_id, "seq": entry.seq}
            outbox.append(self._error(message, data))
        return state

    def _sweep(self, task_id: str, now: float) -> list[Message]:
        holder = f"{self._holder}:{uuid4().hex}"
        if not self._leases.acquire(task_id, holder, self._lease_ttl, self._clock()):
            return []
        try:
            return self._drain(task_id, holder, now)
        finally:
            self._leases.release(task_id, holder)

    def _enforce(self, task_id: str, entries: list[LedgerEntry], now: float) -> list[Message]:
        delivered: list[Message] = []
        for request, started in _waiting_requests(entries):
            elapsed = now - started
            if elapsed >= self._timings.expire_after:
                delivered.extend(self._expire(request))
            elif elapsed >= self._timings.remind_after:
                delivered.extend(self._remind(request, elapsed))
        return delivered

    def _remind(self, request: Message, elapsed: float) -> list[Message]:
        recorded = self._ledger.append(
            request.task_id,
            EntryKind.POLICY,
            {"reminder": request.id, "recipient": request.recipient},
            dedupe_key=f"remind:{request.id}",
        )
        if recorded is None:
            return []
        reminder = new_message(
            task_id=request.task_id,
            sender=EXPIRY,
            recipient=request.recipient,
            act=Act.INFORM,
            parts=[
                DataPart(
                    data={
                        "reminder": request.id,
                        "waiting_seconds": elapsed,
                        "expires_in_seconds": self._timings.expire_after - elapsed,
                    }
                )
            ],
            causal_parent=request.id,
        )
        return [self._emit(reminder)]

    def _expire(self, request: Message) -> list[Message]:
        """Deny an expired request on the approver's behalf through the internal resume path.

        The denial never passes through submit, so no message an outsider submits beforehand
        can suppress it. Under the lease, and only while the request is still pending, the
        policy:expiry decision is recorded and a reject is queued unless one from the
        approver already waits in the inbox; when the task is busy the next tick retries.
        """
        task_id = request.task_id
        holder = f"{self._holder}:{uuid4().hex}"
        if not self._leases.acquire(task_id, holder, self._lease_ttl, self._clock()):
            return []
        try:
            entries = self._ledger.read(task_id)
            still_waiting = _latest_state(entries) is TaskState.INPUT_REQUIRED and any(
                waiting.id == request.id for waiting, _ in _waiting_requests(entries)
            )
            if not still_waiting:
                return []
            self._ledger.append(
                task_id,
                EntryKind.POLICY,
                {"sender": EXPIRY, "request": request.id, "reason": "expired"},
                dedupe_key=f"expired:{request.id}",
            )
            queued = any(
                waiting.act is Act.REJECT
                and waiting.in_reply_to == request.id
                and waiting.sender == request.recipient
                for waiting in self._undrained(task_id)
            )
            if not queued:
                self._accept(
                    new_message(
                        task_id=task_id,
                        sender=request.recipient,
                        recipient=request.sender,
                        act=Act.REJECT,
                        parts=[DataPart(data={"reason": "expired", "by": EXPIRY})],
                        in_reply_to=request.id,
                    )
                )
            return self._drain(task_id, holder)
        finally:
            self._leases.release(task_id, holder)

    def _transition(self, task_id: str, target: TaskState, **detail: Any) -> TaskState:
        """Move the task to target if its lifecycle allows, returning the resulting state."""
        return self._record(task_id, target, **detail)[0]

    def _record(
        self, task_id: str, target: TaskState, **detail: Any
    ) -> tuple[TaskState, LedgerEntry | None]:
        """Record a lifecycle step, returning the resulting state and the entry it wrote.

        Each record is keyed by its position in the task's lifecycle, so concurrent writers
        cannot both record the same step; the loser re-reads and re-checks. A task without
        any record is first recorded as submitted. The entry is None when the lifecycle
        refused or already held the target.
        """
        for _ in range(_MAX_TRANSITION_ATTEMPTS):
            states = [e for e in self._ledger.read(task_id) if e.kind is EntryKind.TASK_STATE]
            current = TaskState(states[-1].payload["state"]) if states else None
            step = TaskState.SUBMITTED if current is None else target
            if current is not None and (current == target or not can_transition(current, target)):
                return current, None
            payload = {"state": step.value, "at": self._clock()}
            if step is target:
                payload.update(detail)
            recorded = self._ledger.append(
                task_id, EntryKind.TASK_STATE, payload, dedupe_key=f"state:{task_id}:{len(states)}"
            )
            if recorded is not None and step is target:
                return target, recorded
        raise RuntimeError(f"task {task_id} lifecycle contended beyond retry bound")

    def _current(self, task_id: str) -> TaskState | None:
        return _latest_state(self._ledger.read(task_id))

    def _undrained(self, task_id: str) -> list[Message]:
        return _undrained_in(self._ledger.read(task_id))

    def _result(self, message: Message, outbox: list[Message]) -> SubmitResult:
        task_id = message.task_id
        waiting = any(queued.id == message.id for queued in self._undrained(task_id))
        state = _QUEUED if waiting else self._current(task_id) or TaskState.SUBMITTED
        return SubmitResult(task_id=task_id, state=state, outbox=tuple(outbox))

    def _duplicate(self, task_id: str) -> SubmitResult:
        state = self._current(task_id) or TaskState.SUBMITTED
        return SubmitResult(task_id=task_id, state=state, outbox=(), duplicate=True)

    def _config(self, task_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": task_id}, "recursion_limit": self._recursion_limit}

    def _error(self, message: Message, data: dict[str, Any]) -> Message:
        """An error from the root answering message, recorded in the ledger."""
        return self._emit(
            new_message(
                task_id=message.task_id,
                sender=self._root.name,
                recipient=message.sender,
                act=Act.ERROR,
                parts=[DataPart(data=data)],
                in_reply_to=message.id,
                causal_parent=message.id,
            )
        )


def _message_key(message_id: str) -> str:
    """Ledger dedupe key of an accepted message, namespaced apart from every internal key."""
    return f"msg:{message_id}"


def _ever_requested(entries: Iterable[LedgerEntry]) -> set[str]:
    """Ids of every request the task has ever waited on."""
    return {
        raw["id"]
        for entry in entries
        if entry.kind is EntryKind.TASK_STATE
        for raw in entry.payload.get("pending", ())
    }


def _delivered_size(entries: Iterable[LedgerEntry]) -> int:
    """Thread inbox size at the last settled state; messages past it are undelivered."""
    size = 0
    for entry in entries:
        if entry.kind is EntryKind.TASK_STATE and "inbox_size" in entry.payload:
            size = entry.payload["inbox_size"]
    return size


def _undrained_in(entries: list[LedgerEntry]) -> list[Message]:
    """Messages queued in the task's inbox that were never marked done, in arrival order."""
    done = {e.payload["message_id"] for e in entries if e.kind is EntryKind.INBOX_DONE}
    queued = (Message.model_validate(e.payload) for e in entries if e.kind is EntryKind.INBOX)
    return [message for message in queued if message.id not in done]


def _unclaimed_notices(entries: list[LedgerEntry]) -> list[tuple[LedgerEntry, str]]:
    """The task's gateway notifications nobody has claimed, each with the key claiming it.

    A notice recorded under notify:{call_id} is claimed by the entry keyed
    notified:{call_id}; this is the only place that derivation lives.
    """
    claimed = {e.dedupe_key for e in entries if (e.dedupe_key or "").startswith("notified:")}
    unclaimed: list[tuple[LedgerEntry, str]] = []
    for entry in entries:
        key = entry.dedupe_key or ""
        if entry.kind is not EntryKind.MESSAGE or not key.startswith(NOTIFY_PREFIX):
            continue
        marker = f"notified:{key.removeprefix(NOTIFY_PREFIX)}"
        if marker not in claimed:
            unclaimed.append((entry, marker))
    return unclaimed


def _latest_state(entries: Iterable[LedgerEntry]) -> TaskState | None:
    latest = None
    for entry in entries:
        if entry.kind is EntryKind.TASK_STATE:
            latest = TaskState(entry.payload["state"])
    return latest


def _waiting_requests(entries: list[LedgerEntry]) -> list[tuple[Message, float]]:
    """Requests the task currently waits on, each with the clock time it first appeared."""
    states = [e for e in entries if e.kind is EntryKind.TASK_STATE]
    started: dict[str, float] = {}
    for entry in states:
        for raw in entry.payload.get("pending", ()):
            started.setdefault(raw["id"], entry.payload["at"])
    current = states[-1].payload.get("pending", ()) if states else ()
    return [(Message.model_validate(raw), started[raw["id"]]) for raw in current]


def _pending(snapshot: StateSnapshot) -> list[_Pending]:
    """Interrupts the task's graph is paused on, with the request each one awaits a reply to.

    An interrupt whose payload is neither an approval request nor a message has no request
    the runtime can match replies against.
    """
    return [_Pending(item.id, _request_of(item.value)) for item in snapshot.interrupts]


def _request_of(value: Any) -> Message | None:
    if isinstance(value, ApprovalRequest):
        return value.request
    if isinstance(value, Message):
        return value
    for model in (ApprovalRequest, Message):
        try:
            parsed = model.model_validate(value)
        except ValidationError:
            continue
        return parsed.request if isinstance(parsed, ApprovalRequest) else parsed
    return None
