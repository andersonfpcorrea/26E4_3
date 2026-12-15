"""An incident's timeline, projected from its Ledger alone.

The core records every message, policy decision, effect and lifecycle step of a task in the
Ledger, so the timeline needs no other source: it is a pure reading of the record, in the
Ledger's seq order. That is the order things were recorded, not their causal order: the
runtime records the messages actors exchange when a run settles, after the policy rows and
effects the gateway recorded during that run, so a run's messages follow its effects. Inbox
bookkeeping is left out, and a message recorded twice, such as an approval reply the
gateway also records for its call, is shown once.
"""

from collections.abc import Mapping
from typing import Any

from primitives.ledger import EntryKind, LedgerEntry, LedgerStore
from pydantic import BaseModel

GATEWAY = "gateway"
RUNTIME = "runtime"


class Row(BaseModel, frozen=True):
    """One line of a timeline: the Ledger seq, what kind of record, who caused it, and what.

    trace is the id of the LangSmith trace the entry was recorded under, when it was traced.
    """

    seq: int
    kind: str
    who: str
    what: str
    trace: str | None = None


def timeline(ledger: LedgerStore, task_id: str) -> list[Row]:
    """The rows of task_id's timeline in Ledger order; an unknown task has none.

    Messages read `sender -> recipient act`, each message id once; query calls read `<actor>
    query <capability>`; calls a remote peer reported read `<actor> reported query
    <capability>`; policy decisions read `policy <capability>
    <outcome> (<likelihood>/<severity>=<score> <level>)`, other policy records name their
    refusal, notice, reminder or expiry; effects read `effect <capability> intent` before
    they run and `effect <capability> <status>` after; lifecycle steps read `state <state>`.
    Effects are credited to the actor that proposed them.
    """
    actors: dict[str, str] = {}
    shown: set[str] = set()
    rows: list[Row] = []
    for entry in ledger.read(task_id):
        message_id = entry.payload.get("id")
        if entry.kind is EntryKind.MESSAGE and isinstance(message_id, str):
            if message_id in shown:
                continue
            shown.add(message_id)
        row = _row(entry, actors)
        if row is not None:
            rows.append(row.model_copy(update={"trace": entry.trace_id}))
    return rows


def _row(entry: LedgerEntry, actors: dict[str, str]) -> Row | None:
    """The timeline row of one Ledger entry, or None for entries the timeline leaves out."""
    payload = entry.payload
    if entry.kind is EntryKind.MESSAGE:
        sender = str(payload.get("sender"))
        what = f"{sender} -> {payload.get('recipient')} {payload.get('act')}"
        return Row(seq=entry.seq, kind="message", who=sender, what=what)
    if entry.kind is EntryKind.CAPABILITY_CALL:
        actor = str(payload.get("actor") or GATEWAY)
        what = f"{actor} query {payload.get('capability')}"
        return Row(seq=entry.seq, kind="query", who=actor, what=what)
    if entry.kind is EntryKind.REPORTED_CALL:
        actor = str(payload.get("actor"))
        what = f"{actor} reported query {payload.get('capability')}"
        return Row(seq=entry.seq, kind="reported", who=actor, what=what)
    if entry.kind is EntryKind.TASK_STATE:
        return Row(seq=entry.seq, kind="state", who=RUNTIME, what=f"state {payload.get('state')}")
    if entry.kind is EntryKind.POLICY:
        return _policy(entry.seq, payload)
    if entry.kind is EntryKind.EFFECT_INTENT:
        actor = str(payload.get("actor"))
        actors[str(payload.get("call_id"))] = actor
        what = f"effect {payload.get('capability')} intent"
        return Row(seq=entry.seq, kind="effect", who=actor, what=what)
    if entry.kind is EntryKind.EFFECT_OUTCOME:
        result = payload.get("result")
        status = result.get("status") if isinstance(result, Mapping) else None
        who = actors.get(str(payload.get("call_id")), GATEWAY)
        what = f"effect {payload.get('capability')} {status}"
        return Row(seq=entry.seq, kind="effect", who=who, what=what)
    return None


def _policy(seq: int, payload: Mapping[str, Any]) -> Row:
    """A policy row: the gateway's decision on an effect, or a runtime policy record."""
    decision = payload.get("decision")
    if isinstance(decision, Mapping):
        what = f"policy {decision.get('capability')} {decision.get('outcome')}"
        assessment = decision.get("assessment")
        if isinstance(assessment, Mapping):
            what += (
                f" ({assessment.get('likelihood')}/{assessment.get('severity')}"
                f"={assessment.get('score')} {assessment.get('level')})"
            )
        if payload.get("tightened") is True:
            what += " tightened"
        return Row(seq=seq, kind="policy", who=GATEWAY, what=what)
    if "refusal" in payload:
        who = GATEWAY if "call_id" in payload else RUNTIME
        return Row(seq=seq, kind="policy", who=who, what=f"policy refusal {payload['refusal']}")
    if "notified" in payload:
        what = f"policy notified {payload.get('recipient')}"
    elif "reminder" in payload:
        what = f"policy reminder {payload.get('recipient')}"
    elif "reason" in payload:
        what = f"policy {payload['reason']} {payload.get('request')}"
    else:
        what = "policy"
    return Row(seq=seq, kind="policy", who=RUNTIME, what=what)
