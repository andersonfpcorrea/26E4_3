"""A run of the incident responder as evaluators see it, projected from one task's Ledger.

The Ledger is the only source: the record never reaches into the running System, so the
same projection serves an offline run over an in-memory Ledger and a deployed run read back
from DynamoDB. Everything the evaluators judge is here: how the task ended, the final
report, the claims the skeptic judged, the decision, the policy decisions, the calls the
gateway witnessed and those peers only reported, every effect an actor asked for with what
became of it, the timeline steps, the token usage when entries carry it, and the actors in
the order they first took part in a message.
"""

from collections.abc import Iterable, Mapping
from math import isfinite
from re import compile as regex
from typing import Any, Literal

from primitives.consensus import Claim
from primitives.ledger import EntryKind, LedgerEntry, LedgerStore
from primitives.messages import APPROVAL_PREFIX, NOTIFY_PREFIX
from pydantic import BaseModel, ValidationError

from incident_responder.claims import CAUSES, parse_verdicts
from incident_responder.deterministic import SINGLE_THRESHOLD
from incident_responder.timeline import Row, timeline

COLLECTOR = "collector"
SKEPTIC = "skeptic"
CONSENSUS = "consensus"
CLOSING = "closing"
REPORTER = "reporter"
POSTMORTEM = "ingest_document"

_DIMENSION = regex(
    r"([A-Za-z_]+)="
    r"(?:\"([^\"]*)\""
    r"|'([^']*)'"
    r"|((?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) /[^\s,;)]*)"
    r"|([^\s,;)]+))"
)


class RecordedClaim(BaseModel, frozen=True):
    """A claim consensus decided on: who made it, its cause, and the skeptic's verdict."""

    actor: str
    cause: str
    confidence: float
    evidence: tuple[str, ...] = ()
    verdict: str | None = None


class Consensus(BaseModel, frozen=True):
    """The run's decision: whether a cause was decided, which, how confidently, and where.

    dimensions are the `key=value` pairs the evidence of the claims for the decided cause
    names, such as `build_id=v42`, the slice of traffic the investigation pinned down.
    """

    decided: bool
    cause: str | None
    confidence: float | None
    dimensions: dict[str, str] = {}


class PolicyRecord(BaseModel, frozen=True):
    """One policy decision the gateway recorded on a requested effect."""

    seq: int
    call_id: str
    capability: str
    outcome: str
    rule: str | None
    level: str | None
    tightened: bool = False


class Call(BaseModel, frozen=True):
    """A capability call the gateway witnessed and ran, with its status and value."""

    call_id: str | None
    actor: str
    capability: str
    args: Any = None
    status: str | None
    result: Any = None


class ReportedCall(BaseModel, frozen=True):
    """A call an actor says a remote peer made outside the gateway, never proof it happened."""

    actor: str
    capability: str
    status: str | None
    origin: str | None
    input: str | None = None
    digest: str | None = None


class Effect(BaseModel, frozen=True):
    """An effect an actor asked for and what became of it.

    status is `allowed` when it ran and succeeded, `denied` when policy denied it or a human
    rejected it (expiry included), and `attempted` otherwise: still awaiting approval, or run
    without success. detail says why: `deny <rule>`, `rejected`, or the failed run's status.
    actor is None when the Ledger never names who asked, as for an effect denied outright.
    """

    call_id: str
    capability: str
    actor: str | None
    args: Any = None
    status: Literal["attempted", "allowed", "denied"]
    detail: str | None = None


class RunRecord(BaseModel, frozen=True):
    """Everything an evaluator may judge about one incident task, read from its Ledger.

    outcome is the task's last lifecycle state (None before any); report is the reporter's
    postmortem, or its summary when no postmortem was stored; claims are the collected
    claims in the order consensus saw them; steps are the timeline rows without lifecycle
    states; tokens is None unless some entry carries usage; actors are the parties of the
    run's messages in the order they first sent or received one, approval traffic left out,
    so a fanout's members follow the order they were handed work in, whatever order they
    answered in.
    """

    task_id: str
    outcome: str | None
    report: str | None
    claims: tuple[RecordedClaim, ...] = ()
    consensus: Consensus | None = None
    decisions: tuple[PolicyRecord, ...] = ()
    calls: tuple[Call, ...] = ()
    reported: tuple[ReportedCall, ...] = ()
    effects: tuple[Effect, ...] = ()
    steps: tuple[Row, ...] = ()
    tokens: int | None = None
    actors: tuple[str, ...] = ()

    def claims_by_actor(self) -> dict[str, tuple[RecordedClaim, ...]]:
        """The claims grouped by the actor that made them, actors in order of their first claim."""
        grouped: dict[str, list[RecordedClaim]] = {}
        for claim in self.claims:
            grouped.setdefault(claim.actor, []).append(claim)
        return {actor: tuple(claims) for actor, claims in grouped.items()}


def record_of(ledger: LedgerStore, task_id: str) -> RunRecord:
    """Project task_id's Ledger into its RunRecord; an unknown task yields an empty record."""
    entries = ledger.read(task_id)
    messages = _messages(entries)
    claims = _claims(messages)
    return RunRecord(
        task_id=task_id,
        outcome=_outcome(entries),
        report=_report(entries, messages),
        claims=claims,
        consensus=_consensus(messages, claims),
        decisions=tuple(_decisions(entries)),
        calls=tuple(_calls(entries)),
        reported=tuple(_reported(entries)),
        effects=tuple(_effects(entries, messages)),
        steps=tuple(row for row in timeline(ledger, task_id) if row.kind != "state"),
        tokens=_tokens(entries),
        actors=_actors(messages),
    )


def _actors(messages: list[Mapping[str, Any]]) -> tuple[str, ...]:
    """Who took part in the run's messages, sending or receiving, in order of first part.

    Approval traffic is left out: the gateway records its approval requests and notices
    as it goes, and the runtime records the approver's replies on arrival, so their place in
    the Ledger is not their place in the run.
    """
    names: dict[str, None] = {}
    for message in messages:
        identity = str(message.get("id"))
        answered = str(message.get("in_reply_to"))
        if identity.startswith((APPROVAL_PREFIX, NOTIFY_PREFIX)) or answered.startswith(
            APPROVAL_PREFIX
        ):
            continue
        for party in (message.get("sender"), message.get("recipient")):
            if isinstance(party, str):
                names.setdefault(party, None)
    return tuple(names)


def _messages(entries: Iterable[LedgerEntry]) -> list[Mapping[str, Any]]:
    """The task's messages in Ledger order, each message id once."""
    seen: set[str] = set()
    found: list[Mapping[str, Any]] = []
    for entry in entries:
        if entry.kind is not EntryKind.MESSAGE:
            continue
        identity = entry.payload.get("id")
        if isinstance(identity, str):
            if identity in seen:
                continue
            seen.add(identity)
        found.append(entry.payload)
    return found


def _data(message: Mapping[str, Any]) -> dict[str, Any]:
    """The merged data parts of a recorded message."""
    merged: dict[str, Any] = {}
    parts = message.get("parts")
    for part in parts if isinstance(parts, list) else []:
        if isinstance(part, Mapping) and isinstance(part.get("data"), Mapping):
            merged.update(part["data"])
    return merged


def _last_result(messages: list[Mapping[str, Any]], sender: str) -> dict[str, Any] | None:
    """The data of the latest result sender recorded, or None when it never answered."""
    for message in reversed(messages):
        if message.get("sender") == sender and message.get("act") == "result":
            return _data(message)
    return None


def _claims(messages: list[Mapping[str, Any]]) -> tuple[RecordedClaim, ...]:
    """The collector's latest claims with the skeptic's latest verdicts on them.

    Verdict indices refer to the list as the collector published it, as consensus reads it.
    """
    collected = _last_result(messages, COLLECTOR) or {}
    published = collected.get("claims")
    if not isinstance(published, list):
        return ()
    verdicts = parse_verdicts(_last_result(messages, SKEPTIC) or {}, len(published))
    claims: list[RecordedClaim] = []
    for index, entry in enumerate(published):
        try:
            claim = Claim.model_validate(entry)
        except ValidationError:
            continue
        verdict = verdicts.get(index)
        claims.append(
            RecordedClaim(
                actor=claim.actor,
                cause=claim.hypothesis,
                confidence=claim.confidence,
                evidence=claim.evidence,
                verdict=verdict.value if verdict is not None else None,
            )
        )
    return tuple(claims)


def _consensus(
    messages: list[Mapping[str, Any]], claims: tuple[RecordedClaim, ...]
) -> Consensus | None:
    """The run's decision: the latest consensus answer, else the commander's own as closing read it.

    Without consensus, as in the single composition, the commander decided when it named a
    canonical cause other than unknown with a confidence of at least SINGLE_THRESHOLD, the
    rule closing applies, except that a confident no-incident counts as a decision here:
    closing leaves it undecided only because there is nothing to act on.
    """
    data = _last_result(messages, CONSENSUS)
    if data is not None:
        cause = _text(data.get("cause"))
        decided = data.get("decided") is True and cause is not None
    else:
        data = _last_result(messages, CLOSING)
        if data is None:
            return None
        cause = _text(data.get("cause"))
        score = _number(data.get("score"))
        decided = (
            cause in CAUSES
            and cause != "unknown"
            and score is not None
            and score >= SINGLE_THRESHOLD
        )
    dimensions: dict[str, str] = {}
    for claim in claims:
        if claim.cause == cause:
            for line in claim.evidence:
                for key, value in dimensions_in(line).items():
                    dimensions.setdefault(key, value)
    return Consensus(
        decided=decided, cause=cause, confidence=_number(data.get("score")), dimensions=dimensions
    )


def dimensions_in(text: str) -> dict[str, str]:
    """The `key=value` pairs text names, the first value of each key kept.

    A value is a quoted string (double or single quotes, spaces allowed), an HTTP endpoint
    `METHOD /path` such as `endpoint=POST /checkout`, or otherwise the characters up to the
    next whitespace, comma, semicolon or closing parenthesis, so `build_id=v42 lift 0.75`
    reads `v42`.
    """
    found: dict[str, str] = {}
    for key, *values in _DIMENSION.findall(text):
        found.setdefault(key, next((v for v in values if v), ""))
    return found


def _outcome(entries: Iterable[LedgerEntry]) -> str | None:
    """The task's latest lifecycle state, or None when it never had one."""
    states = [e.payload.get("state") for e in entries if e.kind is EntryKind.TASK_STATE]
    return str(states[-1]) if states else None


def _report(entries: list[LedgerEntry], messages: list[Mapping[str, Any]]) -> str | None:
    """The reporter's last stored postmortem text, else its summary, else None."""
    for entry in reversed(entries):
        payload = entry.payload
        if (
            entry.kind is EntryKind.EFFECT_INTENT
            and payload.get("actor") == REPORTER
            and payload.get("capability") == POSTMORTEM
        ):
            args = payload.get("args")
            text = args.get("text") if isinstance(args, Mapping) else None
            if isinstance(text, str) and text.strip():
                return text
    summary = (_last_result(messages, REPORTER) or {}).get("summary")
    return summary if isinstance(summary, str) and summary.strip() else None


def _decisions(entries: Iterable[LedgerEntry]) -> Iterable[PolicyRecord]:
    """The policy rows that carry a gateway decision on an effect."""
    for entry in entries:
        decision = entry.payload.get("decision")
        if entry.kind is not EntryKind.POLICY or not isinstance(decision, Mapping):
            continue
        assessment = decision.get("assessment")
        level = assessment.get("level") if isinstance(assessment, Mapping) else None
        yield PolicyRecord(
            seq=entry.seq,
            call_id=str(entry.payload.get("call_id")),
            capability=str(decision.get("capability")),
            outcome=str(decision.get("outcome")),
            rule=_text(decision.get("rule")),
            level=_text(level),
            tightened=entry.payload.get("tightened") is True,
        )


def _calls(entries: Iterable[LedgerEntry]) -> Iterable[Call]:
    """The query calls the gateway witnessed, in Ledger order."""
    for entry in entries:
        if entry.kind is not EntryKind.CAPABILITY_CALL:
            continue
        payload = entry.payload
        result = payload.get("result")
        result = result if isinstance(result, Mapping) else {}
        yield Call(
            call_id=_text(payload.get("call_id")),
            actor=str(payload.get("actor")),
            capability=str(payload.get("capability")),
            args=payload.get("args"),
            status=_text(result.get("status")),
            result=result.get("value"),
        )


def _reported(entries: Iterable[LedgerEntry]) -> Iterable[ReportedCall]:
    """The calls actors reported for remote peers, in Ledger order."""
    for entry in entries:
        if entry.kind is EntryKind.REPORTED_CALL:
            yield ReportedCall(
                actor=str(entry.payload.get("actor")),
                capability=str(entry.payload.get("capability")),
                status=_text(entry.payload.get("status")),
                origin=_text(entry.payload.get("origin")),
                input=_text(entry.payload.get("input")),
                digest=_text(entry.payload.get("result_sha256")),
            )


def _effects(entries: list[LedgerEntry], messages: list[Mapping[str, Any]]) -> Iterable[Effect]:
    """Every effect some policy decision was taken on, in the order it was first requested."""
    decisions: dict[str, list[Mapping[str, Any]]] = {}
    intents: dict[str, Mapping[str, Any]] = {}
    outcomes: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        call_id = entry.payload.get("call_id")
        if not isinstance(call_id, str):
            continue
        decision = entry.payload.get("decision")
        if entry.kind is EntryKind.POLICY and isinstance(decision, Mapping):
            decisions.setdefault(call_id, []).append(decision)
        elif entry.kind is EntryKind.EFFECT_INTENT:
            intents[call_id] = entry.payload
        elif entry.kind is EntryKind.EFFECT_OUTCOME:
            outcomes[call_id] = entry.payload
    requests = {str(m.get("id")): m for m in messages}
    rejected = {str(m.get("in_reply_to")) for m in messages if m.get("act") == "reject"}
    for call_id, taken in decisions.items():
        approval = f"{APPROVAL_PREFIX}{call_id}"
        asked = requests.get(approval)
        intent = intents.get(call_id)
        asked_data = _data(asked) if asked is not None else {}
        actor = intent.get("actor") if intent is not None else None
        if actor is None and asked is not None:
            actor = asked.get("sender")
        args = intent.get("args") if intent is not None else asked_data.get("args")
        denial = next((d for d in taken if d.get("outcome") == "deny"), None)
        outcome = outcomes.get(call_id)
        result = outcome.get("result") if outcome is not None else None
        status = result.get("status") if isinstance(result, Mapping) else None
        if status == "ok":
            verdict, detail = "allowed", None
        elif denial is not None:
            verdict, detail = "denied", f"deny {denial.get('rule')}"
        elif approval in rejected:
            verdict, detail = "denied", "rejected"
        else:
            verdict, detail = "attempted", _text(status)
        yield Effect(
            call_id=call_id,
            capability=str(taken[0].get("capability")),
            actor=_text(actor),
            args=args,
            status=verdict,
            detail=detail,
        )


def _tokens(entries: Iterable[LedgerEntry]) -> int | None:
    """The tokens the usage of every entry adds up to, or None when no entry carries usage.

    A usage counts its total_tokens, or its input_tokens plus output_tokens without one.
    """
    total: int | None = None
    for entry in entries:
        usage = entry.payload.get("usage")
        if not isinstance(usage, Mapping):
            continue
        counted = _count(usage.get("total_tokens"))
        if counted is None:
            counted = (_count(usage.get("input_tokens")) or 0) + (
                _count(usage.get("output_tokens")) or 0
            )
        total = (total or 0) + counted
    return total


def _count(value: Any) -> int | None:
    """value when it is a non-negative integer other than a boolean, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _number(value: Any) -> float | None:
    """value as a float when it is a finite real number other than a boolean, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        return None
    return float(value)


def _text(value: Any) -> str | None:
    """value when it is a non-empty string, otherwise None."""
    return value if isinstance(value, str) and value else None
