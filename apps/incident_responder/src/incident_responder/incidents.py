"""Incidents and the operator's autonomy, read from the Ledger alone.

The responder's tasks share one Ledger with its own records: the operator task (commands
and autonomy changes, the Telegram door's COMMAND_TASK) and one slo:<name> task per SLO
holding its incident claims. These pure readings tell incidents apart from those records,
name each incident's SLO and latest lifecycle state, and find the autonomy profile the
operator task last recorded, so the worker, the HTTP API and in-process viewers all read
the record the same way.
"""

from collections.abc import Iterable
from typing import NamedTuple

from primitives.ledger import EntryKind, LedgerEntry, LedgerStore, latest_entry
from primitives.messages import Message, data_of
from primitives.tasks import TERMINAL, TaskState
from primitives_aws.telegram import COMMAND_TASK

from incident_responder.config import AUTONOMIES

CLAIM_PREFIX = "slo:"
SCAN_LIMIT = 100


class Incident(NamedTuple):
    """An incident task in its latest lifecycle state, with the SLO it was opened for."""

    task_id: str
    slo: str | None
    state: TaskState


def reserved_task(task_id: str) -> bool:
    """Whether task_id is one of the worker's own records rather than an incident.

    The operator task holds operator commands and autonomy changes, and every slo:<name>
    task holds that SLO's incident claims. No door may submit a message to either.
    """
    return task_id == COMMAND_TASK or task_id.startswith(CLAIM_PREFIX)


def incidents(ledger: LedgerStore, limit: int = SCAN_LIMIT) -> list[Incident]:
    """Incidents among the limit most recently written tasks, newest first.

    A task is an incident once the runtime recorded a lifecycle state for it. The operator
    task and correlation markers have no lifecycle, so they never count.
    """
    found: list[Incident] = []
    for task_id in ledger.task_ids(limit=limit):
        if reserved_task(task_id):
            continue
        entries = ledger.read(task_id)
        state = latest_state(entries)
        if state is not None:
            found.append(Incident(task_id, _slo_of(entries), state))
    return found


def open_incidents(ledger: LedgerStore, limit: int = SCAN_LIMIT) -> list[Incident]:
    """Incidents among the limit most recently written tasks that have not ended, newest first."""
    return [found for found in incidents(ledger, limit) if found.state not in TERMINAL]


def recorded_autonomy(ledger: LedgerStore) -> str | None:
    """The autonomy profile the latest change on the operator task set, None before any.

    Every worker container adopts this profile before each record it handles, so it is the
    autonomy in force for the deployment, whatever one container holds in memory. The
    operator task is read back from its newest entry only as far as that change.
    """
    entry = latest_entry(ledger, COMMAND_TASK, lambda e: autonomy_of(e) is not None)
    return autonomy_of(entry) if entry is not None else None


def autonomy_of(entry: LedgerEntry) -> str | None:
    """The autonomy profile an operator task entry records a change to, None for others."""
    profile = entry.payload.get("autonomy") if entry.kind is EntryKind.POLICY else None
    return profile if profile in AUTONOMIES else None


def latest_state(entries: Iterable[LedgerEntry]) -> TaskState | None:
    """The task's lifecycle state in its last recorded step, None before the first."""
    state = None
    for entry in entries:
        if entry.kind is EntryKind.TASK_STATE:
            state = TaskState(entry.payload["state"])
    return state


def _slo_of(entries: Iterable[LedgerEntry]) -> str | None:
    """The SLO named in the data of the first message recorded on a task.

    An incident's first message is the one that opened it: a burn alarm names the SLO it
    burns, and a message from another door names it when its sender did.
    """
    for entry in entries:
        if entry.kind is EntryKind.MESSAGE:
            slo = data_of(Message.model_validate(entry.payload)).get("slo")
            return slo if isinstance(slo, str) else None
    return None
