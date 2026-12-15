from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel


class EntryKind(StrEnum):
    """Category of a ledger record, describing what part of a task's history it captures.

    CAPABILITY_CALL rows are calls the gateway witnessed and ran itself; REPORTED_CALL rows
    are calls an actor says a peer made outside the gateway, kept for audit and never to be
    trusted as evidence of what happened.
    """

    MESSAGE = "message"
    TASK_STATE = "task_state"
    POLICY = "policy"
    CAPABILITY_CALL = "capability_call"
    EFFECT_INTENT = "effect_intent"
    EFFECT_OUTCOME = "effect_outcome"
    INBOX = "inbox"
    INBOX_DONE = "inbox_done"
    REPORTED_CALL = "reported_call"


class LedgerEntry(BaseModel, frozen=True):
    """Immutable record in a task's append-only history, ordered by its per-task seq.

    recorded_at is informational wall-clock time and never used for ordering.
    """

    task_id: str
    seq: int
    kind: EntryKind
    payload: dict[str, Any]
    dedupe_key: str | None
    trace_id: str | None
    recorded_at: datetime


class LedgerStore(Protocol):
    """Append-only, per-task ordered event log with idempotent writes."""

    def append(
        self,
        task_id: str,
        kind: EntryKind,
        payload: dict[str, Any],
        *,
        dedupe_key: str | None = None,
        trace_id: str | None = None,
    ) -> LedgerEntry | None:
        """Record an entry with the next gap-free seq for the task.

        Returns None, without raising, when dedupe_key already exists for that task.
        """
        ...

    def read(self, task_id: str, after_seq: int = 0) -> list[LedgerEntry]:
        """Return the task's entries with seq greater than after_seq, in seq order."""
        ...

    def find(self, task_id: str, dedupe_key: str) -> LedgerEntry | None:
        """Return the task's entry recorded under dedupe_key, or None."""
        ...

    def task_ids(self, limit: int = 100) -> list[str]:
        """Return up to limit task ids, the most recently written first."""
        ...


@runtime_checkable
class OpenTaskIndex(Protocol):
    """Optional LedgerStore capability: which tasks were written since they were last closed.

    Every append opens its task; close_task closes it only while nothing was written after
    the seq the caller looked at, so a write racing a close always leaves the task open. A
    reader that closes the tasks it has nothing left to do for then visits only tasks that
    changed since, instead of every recently written one.
    """

    def open_task_ids(self, limit: int = 100) -> list[str]:
        """Return up to limit open task ids, the most recently written first."""
        ...

    def close_task(self, task_id: str, seq: int) -> bool:
        """Close the task if seq is still its last entry; False, leaving it open, otherwise."""
        ...


@runtime_checkable
class BackwardReader(Protocol):
    """Optional LedgerStore capability: a task's history read from its newest entry back.

    A reader after the latest entry of some kind pays for the entries written since it,
    not for the whole history.
    """

    def read_back(
        self, task_id: str, before_seq: int | None = None, limit: int = 100
    ) -> list[LedgerEntry]:
        """Return up to limit of the task's entries with seq below before_seq, newest first.

        before_seq None starts from the newest entry.
        """
        ...


def latest_entry(
    store: LedgerStore, task_id: str, matches: Callable[[LedgerEntry], bool], page: int = 50
) -> LedgerEntry | None:
    """The task's newest entry that matches, or None when no entry does.

    A store that is a BackwardReader is read back page by page from the newest entry, so
    only the entries after the match are read; any other store is read whole.
    """
    if not isinstance(store, BackwardReader):
        return next((e for e in reversed(store.read(task_id)) if matches(e)), None)
    before: int | None = None
    while batch := store.read_back(task_id, before_seq=before, limit=page):
        found = next((e for e in batch if matches(e)), None)
        if found is not None:
            return found
        before = batch[-1].seq
    return None


def open_task_ids(store: LedgerStore, limit: int = 100) -> list[str]:
    """Up to limit tasks of store that may need attention, the most recently written first.

    These are the open tasks when store keeps an OpenTaskIndex, and otherwise every recently
    written task, which is a superset of them.
    """
    if isinstance(store, OpenTaskIndex):
        return store.open_task_ids(limit)
    return store.task_ids(limit)


def close_task(store: LedgerStore, task_id: str, seq: int) -> bool:
    """Close the task in store's OpenTaskIndex at seq; False when store keeps none."""
    if isinstance(store, OpenTaskIndex):
        return store.close_task(task_id, seq)
    return False


class TracedLedger:
    """A LedgerStore that stamps every entry it appends with the ambient trace id.

    trace_id is asked on each append, so one TracedLedger follows whichever trace is current
    (a LangSmith run, say) without the core knowing any tracing vendor. An entry appended
    with an explicit trace_id keeps it, and a provider returning None leaves the entry
    unstamped. Reads are delegated untouched.
    """

    def __init__(self, store: LedgerStore, trace_id: Callable[[], str | None]) -> None:
        self._store = store
        self._trace_id = trace_id

    def append(
        self,
        task_id: str,
        kind: EntryKind,
        payload: dict[str, Any],
        *,
        dedupe_key: str | None = None,
        trace_id: str | None = None,
    ) -> LedgerEntry | None:
        """Append to the wrapped store under trace_id, or the provider's when none is given."""
        stamp = trace_id if trace_id is not None else self._trace_id()
        return self._store.append(task_id, kind, payload, dedupe_key=dedupe_key, trace_id=stamp)

    def read(self, task_id: str, after_seq: int = 0) -> list[LedgerEntry]:
        """The wrapped store's entries of the task after after_seq."""
        return self._store.read(task_id, after_seq)

    def find(self, task_id: str, dedupe_key: str) -> LedgerEntry | None:
        """The wrapped store's entry recorded under dedupe_key, or None."""
        return self._store.find(task_id, dedupe_key)

    def read_back(
        self, task_id: str, before_seq: int | None = None, limit: int = 100
    ) -> list[LedgerEntry]:
        """The wrapped store's entries of the task below before_seq, newest first."""
        if isinstance(self._store, BackwardReader):
            return self._store.read_back(task_id, before_seq, limit)
        older = [e for e in self._store.read(task_id) if before_seq is None or e.seq < before_seq]
        return older[::-1][: max(limit, 0)]

    def task_ids(self, limit: int = 100) -> list[str]:
        """The wrapped store's most recently written task ids."""
        return self._store.task_ids(limit)

    def open_task_ids(self, limit: int = 100) -> list[str]:
        """The wrapped store's open task ids, or its recent ones when it keeps no index."""
        return open_task_ids(self._store, limit)

    def close_task(self, task_id: str, seq: int) -> bool:
        """Close the task in the wrapped store's index; False when it keeps none."""
        return close_task(self._store, task_id, seq)
