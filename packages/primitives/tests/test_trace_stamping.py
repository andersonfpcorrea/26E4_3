from langgraph.checkpoint.memory import InMemorySaver
from primitives.actors import ActorContext, FunctionActor
from primitives.adapters.memory import InMemoryLeases, InMemoryLedger
from primitives.capabilities import CapabilityRegistry
from primitives.composition import sequence
from primitives.gateway import Gateway
from primitives.ledger import EntryKind, TracedLedger, latest_entry
from primitives.messages import Act, DataPart, Message, new_message
from primitives.policy import PROFILES
from primitives.runtime import Runtime
from primitives.state import checkpoint_serde


def _reply(message: Message, context: ActorContext) -> list[Message]:
    return [
        new_message(
            task_id=message.task_id,
            sender="worker",
            recipient="pager",
            act=Act.INFORM,
            parts=[DataPart(data={"done": True})],
        )
    ]


def _runtime(ledger, **extra):
    return Runtime(
        root=sequence("ops", [FunctionActor("worker", _reply)]),
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        **extra,
    )


def _alarm():
    return new_message(task_id="t1", sender="alarm", recipient="ops", act=Act.REQUEST)


def test_runtime_stamps_every_entry_with_the_provided_trace():
    ledger = InMemoryLedger()
    calls = []

    def provider():
        calls.append(1)
        return "trace-1"

    _runtime(ledger, trace_id=provider).submit(_alarm())
    entries = ledger.read("t1")
    assert entries
    assert {entry.trace_id for entry in entries} == {"trace-1"}
    assert calls


def test_runtime_without_a_provider_leaves_entries_unstamped():
    ledger = InMemoryLedger()
    _runtime(ledger).submit(_alarm())
    assert {entry.trace_id for entry in ledger.read("t1")} == {None}


def test_provider_returning_none_leaves_entries_unstamped():
    ledger = InMemoryLedger()
    _runtime(ledger, trace_id=lambda: None).submit(_alarm())
    assert {entry.trace_id for entry in ledger.read("t1")} == {None}


def test_gateway_stamps_its_records():
    ledger = InMemoryLedger()
    gateway = Gateway(
        registry=CapabilityRegistry([]),
        ledger=ledger,
        profile_provider=lambda: PROFILES["balanced"],
        approver="on-call",
        trace_id=lambda: "trace-g",
    )
    gateway.call(task_id="t", actor="a", allowed=[], name="rollback", args={}, call_id="c1")
    entries = ledger.read("t")
    assert entries
    assert {entry.trace_id for entry in entries} == {"trace-g"}


def test_explicit_trace_is_not_overridden_and_reads_pass_through():
    ledger = InMemoryLedger()
    traced = TracedLedger(ledger, lambda: "ambient")
    explicit = traced.append("t", EntryKind.MESSAGE, {}, trace_id="mine")
    ambient = traced.append("t", EntryKind.MESSAGE, {}, dedupe_key="k")
    assert explicit.trace_id == "mine"
    assert ambient.trace_id == "ambient"
    assert traced.find("t", "k") == ambient
    assert [e.seq for e in traced.read("t")] == [1, 2]
    assert traced.task_ids() == ["t"]


class _RecentOnly:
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


def test_traced_ledger_passes_the_open_task_index_through():
    traced = TracedLedger(InMemoryLedger(), lambda: None)
    entry = traced.append("t", EntryKind.MESSAGE, {})
    assert traced.open_task_ids() == ["t"]
    assert traced.close_task("t", entry.seq)
    assert traced.open_task_ids() == []


def test_a_store_without_an_open_task_index_lists_recent_tasks_and_never_closes():
    traced = TracedLedger(_RecentOnly(), lambda: None)
    entry = traced.append("t", EntryKind.MESSAGE, {})
    assert not traced.close_task("t", entry.seq)
    assert traced.open_task_ids() == ["t"]


def _is_policy(entry):
    return entry.kind is EntryKind.POLICY


def test_latest_entry_reads_back_only_as_far_as_the_match():
    ledger = InMemoryLedger()
    for _ in range(200):
        ledger.append("t", EntryKind.MESSAGE, {})
    ledger.append("t", EntryKind.POLICY, {"n": 1})
    target = ledger.append("t", EntryKind.POLICY, {"n": 2})
    for _ in range(7):
        ledger.append("t", EntryKind.MESSAGE, {})
    pages = []
    read_back = ledger.read_back

    def spy(task_id, before_seq=None, limit=100):
        page = read_back(task_id, before_seq, limit)
        pages.append(len(page))
        return page

    ledger.read_back = spy
    ledger.read = None
    assert latest_entry(ledger, "t", _is_policy, page=5) == target
    assert pages == [5, 5]
    assert latest_entry(ledger, "t", lambda e: False, page=100) is None
    assert latest_entry(ledger, "none", _is_policy) is None


def test_latest_entry_reads_a_store_without_backward_reads_whole():
    store = _RecentOnly()
    store.append("t", EntryKind.POLICY, {"n": 1})
    newest = store.append("t", EntryKind.POLICY, {"n": 2})
    store.append("t", EntryKind.MESSAGE, {})
    assert latest_entry(store, "t", _is_policy) == newest
    traced = TracedLedger(store, lambda: None)
    assert [e.seq for e in traced.read_back("t", before_seq=3, limit=1)] == [2]
    assert latest_entry(traced, "t", _is_policy) == newest
