"""The incident's deterministic actors: plain functions between the model-driven ones.

intake turns the alarm into SLO context, collector and consensus turn the analysts' and the
skeptic's answers into a decision, consensus_accepts and reinvestigation make that decision
the accept gate of the investigation's critique loop and write the analysts' next round,
decision answers with the loop's final decision, monitor checks a remediation, briefing and
closing turn the shared facts into the requests of the remediator and of the auditor and
reporter, and escalation tells the on-call human how the incident ended.

Every actor here is total: whatever arrives, malformed data included, it answers its
sender with one well-formed `result`. Decisions are read from shared facts written by the
actors that own them, never from the inbound text, so a model cannot talk a later step into
a decision it did not make.
"""

from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from typing import Any

from primitives.actors import ActorContext, FunctionActor
from primitives.consensus import Claim, Verdict, weighted_consensus
from primitives.messages import Act, DataPart, Message, Part, TextPart, data_of, new_message
from pydantic import ValidationError

from incident_responder.claims import CAUSES, parse_claims, parse_verdicts
from incident_responder.config import SloFile
from incident_responder.mitigations import is_mitigation

SINGLE_THRESHOLD = 0.6

ANALYSTS: tuple[str, ...] = ("metrics-analyst", "change-analyst", "events-analyst")


def intake(*, slos: SloFile, clock: Callable[[], float]) -> FunctionActor:
    """The `intake` actor: turns an alarm `{"slo": ...}` into the incident's SLO context.

    An SLO missing from the SLO file yields `{"slo", "known": false, "reason":
    "unknown-slo"}`, slo being null when the alarm names none. A defined SLO yields `{"slo",
    "known": true, "service", "evidence", "reason", "fast_burn", "slow_burn",
    "budget_remaining", "alarm_at"}`, the service coming from the SLO file and alarm_at being
    clock() when the alarm is taken in. evidence is "available" with the budget_status
    numbers and a null reason when the call succeeds. Otherwise it is "unavailable", the
    burn fields are null and reason says why: the capability's refusal, or
    "budget-status-<status>" ("malformed" for an ok call without a status object), so a
    missing measurement is never mistaken for the absence of an incident.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        slo = _text(data_of(message).get("slo"))
        spec = next((s for s in slos.slos if s.name == slo), None)
        if spec is None:
            return [_reply(message, context, {"slo": slo, "known": False, "reason": "unknown-slo"})]
        result = context.call("budget_status", {"slo": spec.name})
        known = {"slo": spec.name, "known": True, "service": spec.service}
        status = result.value
        if result.status != "ok" or not isinstance(status, Mapping) or "refused" in status:
            if result.status != "ok":
                reason = f"budget-status-{result.status}"
            elif isinstance(status, Mapping):
                reason = _text(status["refused"]) or "budget-status-malformed"
            else:
                reason = "budget-status-malformed"
            data = {
                **known,
                "evidence": "unavailable",
                "reason": reason,
                "fast_burn": None,
                "slow_burn": None,
                "budget_remaining": None,
                "alarm_at": clock(),
            }
            return [_reply(message, context, data)]
        data = {
            **known,
            "evidence": "available",
            "reason": None,
            "fast_burn": status.get("fast_burn") is True,
            "slow_burn": status.get("slow_burn") is True,
            "budget_remaining": _number(status.get("budget_remaining")),
            "alarm_at": clock(),
        }
        return [_reply(message, context, data)]

    return FunctionActor("intake", handle, capabilities=("budget_status",))


def collector(analysts: Sequence[str] = ANALYSTS) -> FunctionActor:
    """The `collector` actor: joins the analysts' answers into one numbered list of claims.

    It receives the fanout join payload `{"results": [...]}`, whose results follow the
    analysts' order, and attributes each result to the analyst at the same position. When
    the inbound message carries no results list, as when a commander asks for a review
    after delegating to the analysts itself, it reads each analyst's shared fact
    `<analyst>.claims` in the analysts' order, skipping missing ones. Either way it keeps
    the claims that honour the claims contract. It answers `{"claims": [claim dicts],
    "unattributed": n, "unparsed": [analysts]}`, claims being the shared fact consensus
    decides on, n the number of join results beyond the analysts, which no analyst can be
    credited with and are dropped, and unparsed the analysts, in order, whose answer was not
    a valid claims payload: not an object with a `claims` list, or a non-empty list without
    one valid claim. An analyst answering an empty list is parsed. A text lists the claims
    numbered from 0 so the skeptic can judge them by index.

    Facts carry no order, so the fallback reads each analyst's latest published claims. An
    analyst the commander did not delegate to again in a later round still counts with the
    claims of its last answer; a fresh view needs every analyst to answer again.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        results = data_of(message).get("results")
        unattributed = 0
        if isinstance(results, list):
            answers = list(zip(analysts, results[: len(analysts)], strict=False))
            unattributed = max(len(results) - len(analysts), 0)
        else:
            answers = [
                (actor, {"claims": context.facts[f"{actor}.claims"]})
                for actor in analysts
                if f"{actor}.claims" in context.facts
            ]
        parsed = [(actor, answer, parse_claims(actor, answer)) for actor, answer in answers]
        claims = [claim for _, _, found in parsed for claim in found]
        unparsed = [actor for actor, answer, found in parsed if not _claims_payload(answer, found)]
        lines = [
            f"{index}. {c.actor}: {c.hypothesis} (confidence {c.confidence:.2f})"
            + (f" evidence: {'; '.join(c.evidence)}" if c.evidence else "")
            for index, c in enumerate(claims)
        ]
        text = "Claims to judge:\n" + "\n".join(lines) if lines else "No claims to judge."
        data = {
            "claims": [c.model_dump(mode="json") for c in claims],
            "unattributed": unattributed,
            "unparsed": unparsed,
        }
        return [_reply(message, context, data, text)]

    return FunctionActor("collector", handle)


def consensus(
    *, weights: Mapping[str, float], threshold: float = 0.6, margin: float = 0.2
) -> FunctionActor:
    """The `consensus` actor: decides the cause from the collected claims and their verdicts.

    Claims come from the shared fact `collector.claims` and verdicts from the inbound skeptic
    answer `{"verdicts": [...]}`; claims inside the inbound message are ignored, so the
    skeptic can only judge claims, never add them. Verdict indices refer to the collected
    list as published, even when an entry of it fails validation. The answer is `{"decided",
    "cause", "score", "scores", "rule"}` from weighted_consensus with the given weights,
    threshold and margin, plus `challenges`: every claim the skeptic contested or refuted, as
    `{"index", "actor", "cause", "verdict"}` in published order, so the accept gate and the
    analysts' next round see what was disputed without scoring anything again, and
    `history`: the shared fact consensus.history with this decision (`{"decided", "cause",
    "score", "scores", "rule"}`) appended, one entry per time consensus ran in the task.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        published = context.facts.get("collector.claims")
        if not isinstance(published, list):
            published = []
        claims: list[Claim] = []
        positions: dict[int, int] = {}
        for index, entry in enumerate(published):
            try:
                claim = Claim.model_validate(entry)
            except ValidationError:
                continue
            positions[index] = len(claims)
            claims.append(claim)
        verdicts = {
            positions[index]: verdict
            for index, verdict in parse_verdicts(data_of(message), len(published)).items()
            if index in positions
        }
        result = weighted_consensus(claims, verdicts, weights, threshold, margin)
        indices = {position: index for index, position in positions.items()}
        challenges = [
            {
                "index": indices[position],
                "actor": claims[position].actor,
                "cause": claims[position].hypothesis,
                "verdict": verdict.value,
            }
            for position, verdict in sorted(verdicts.items())
            if verdict is not Verdict.SUPPORTED
        ]
        decided = {
            "decided": result.decided,
            "cause": result.hypothesis,
            "score": result.score,
            "scores": result.scores,
            "rule": result.rule,
        }
        history = context.facts.get("consensus.history")
        earlier = list(history) if isinstance(history, list) else []
        data = {**decided, "challenges": challenges, "history": [*earlier, decided]}
        return [_reply(message, context, data)]

    return FunctionActor("consensus", handle)


def consensus_accepts(feedback: Message) -> bool:
    """The investigation's accept gate: a decided cause that no verdict disputes.

    feedback is the consensus answer closing a round of the critique loop. It accepts when
    consensus decided a cause and none of the claims backing that cause was contested or
    refuted, so a decision carried only by the claims the skeptic did not challenge still
    gets one more round. An error, an undecided answer or a malformed one is never accepted;
    the loop's round limit then ends the investigation with the last decision.
    """
    if feedback.act is not Act.RESULT:
        return False
    data = data_of(feedback)
    cause = _text(data.get("cause"))
    challenges = data.get("challenges")
    if data.get("decided") is not True or cause is None or not isinstance(challenges, list):
        return False
    return not any(
        isinstance(entry, Mapping) and entry.get("cause") == cause for entry in challenges
    )


def reinvestigation(request: Message, feedback: Message) -> list[Part]:
    """The analysts' request for another round: the original request, then the dispute.

    The original parts come first and unchanged, so every analyst still sees the alarm; a
    text then names each challenged claim (`<actor>: <cause> <verdict>`) and the previous
    decision, and a data part carries `{"previous": {"decided", "cause", "rule"},
    "challenges": [...]}`, keeping only well-formed challenges.
    """
    data = data_of(feedback)
    raw = data.get("challenges")
    challenges = [
        dict(entry)
        for entry in (raw if isinstance(raw, list) else [])
        if isinstance(entry, Mapping)
        and all(_text(entry.get(key)) for key in ("actor", "cause", "verdict"))
    ]
    previous = {
        "decided": data.get("decided") is True,
        "cause": _text(data.get("cause")),
        "rule": _text(data.get("rule")),
    }
    if previous["decided"]:
        outcome = f"consensus leaned to {previous['cause']}"
    else:
        outcome = f"no cause was decided ({previous['rule'] or 'no consensus'})"
    disputed = "; ".join(
        f"{entry['actor']}: {entry['cause']} {entry['verdict']}" for entry in challenges
    )
    text = f"Investigate again: {outcome}. " + (
        f"The skeptic challenged {disputed}. Recheck these with your tools."
        if challenges
        else "Look for the evidence that would separate the competing causes."
    )
    return [
        *request.parts,
        TextPart(text=text),
        DataPart(data={"previous": previous, "challenges": challenges}),
    ]


def decision() -> FunctionActor:
    """The `decision` actor: answers the investigation with its final consensus decision.

    It runs after the critique loop, whose answer is the analysts' last collected claims and
    the rounds taken, and answers `{"decided", "cause", "score", "scores", "rule", "rounds",
    "round", "contested"}`. The decision is the last round's, from consensus.*; when that
    round is undecided but an earlier round of this loop decided, it is the decided round
    with the highest score instead, with contested true, since a later round of the same
    loop could no longer confirm it. The loop's rounds are the last `rounds` entries of
    consensus.history, rounds coming from the inbound answer and being null when it is not a
    positive integer, in which case only the last round counts. round is the 1-based round
    the decision comes from. A one-line text states it. The decision is read from facts,
    never from the inbound message; acting on it is left to the facts consensus wrote last,
    so a contested decision informs the commander and the on-call human but no remediation.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        facts = context.facts
        rounds = data_of(message).get("rounds")
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            rounds = None
        scores = facts.get("consensus.scores")
        final = {
            **_decision(facts),
            "scores": dict(scores) if isinstance(scores, Mapping) else {},
            "rule": _text(facts.get("consensus.rule")),
        }
        chosen, round_, contested = final, rounds, False
        if not final["decided"] and rounds is not None:
            history = facts.get("consensus.history")
            window = history[-rounds:] if isinstance(history, list) else []
            earlier = [
                (_number(entry.get("score")) or 0.0, position, entry)
                for position, entry in enumerate(window[:-1], start=rounds - len(window) + 1)
                if isinstance(entry, Mapping)
                and entry.get("decided") is True
                and _text(entry.get("cause")) is not None
            ]
            if earlier:
                score, round_, entry = max(earlier, key=lambda item: (item[0], -item[1]))
                entry_scores = entry.get("scores")
                chosen = {
                    "decided": True,
                    "cause": _text(entry.get("cause")),
                    "score": score,
                    "scores": dict(entry_scores) if isinstance(entry_scores, Mapping) else {},
                    "rule": _text(entry.get("rule")),
                }
                contested = True
        data = {**chosen, "rounds": rounds, "round": round_, "contested": contested}
        if data["decided"]:
            text = f"Decided cause {data['cause']} (score {data['score']:.2f})"
            if contested:
                text += f" in round {round_}, contested in a later round"
        else:
            text = "No decided cause" + (f" ({data['rule']})" if data["rule"] else "")
        if rounds is not None:
            text += f"{',' if contested else ''} after {rounds} round{'' if rounds == 1 else 's'}"
        return [_reply(message, context, data, text)]

    return FunctionActor("decision", handle)


def monitor(*, clock: Callable[[], float]) -> FunctionActor:
    """The `monitor` actor: checks whether the remediation recorded for the task healed the SLO.

    What happened comes from the Ledger, not from the remediator: it lists the task's
    actions and verifies whenever a remediation (a capability of some mitigation set) is
    recorded with status ok, calling verify for the SLO of `intake.slo` with since = clock(),
    the moment it runs right after the remediator. It answers `{"verified", "burn_rate_5m",
    "reason"}`: verified and the rate as verify reports them, or verified null with reason
    `no-action` when nothing was remediated, `unknown-slo`, the refusal of verify, or the
    status of a failed call (list_actions included). When the inbound remediator answer
    (`action`, a non-empty string) disagrees with the recorded remediations, reason also
    reads `self-report <action|none> vs recorded <capabilities|none>`, joined with `; `.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        def outcome(verified: Any, rate: Any, *reasons: Any) -> list[Message]:
            found = [text for text in (_text(r) for r in reasons) if text is not None]
            data = {
                "verified": verified if isinstance(verified, bool) else None,
                "burn_rate_5m": _number(rate),
                "reason": "; ".join(found) or None,
            }
            return [_reply(message, context, data)]

        listed = context.call("list_actions", {"task_id": context.task_id})
        if listed.status != "ok" or not isinstance(listed.value, list):
            return outcome(None, None, listed.status)
        recorded = list(
            dict.fromkeys(
                action["capability"]
                for action in listed.value
                if isinstance(action, Mapping)
                and action.get("status") == "ok"
                and isinstance(action.get("capability"), str)
                and is_mitigation(action["capability"])
            )
        )
        claimed = _text(data_of(message).get("action"))
        agrees = claimed in recorded if claimed is not None else not recorded
        mismatch = None
        if not agrees:
            mismatch = (
                f"self-report {claimed or 'none'} vs recorded {', '.join(recorded) or 'none'}"
            )
        if not recorded:
            return outcome(None, None, "no-action", mismatch)
        slo = _text(context.facts.get("intake.slo"))
        if slo is None or context.facts.get("intake.known") is not True:
            return outcome(None, None, "unknown-slo", mismatch)
        result = context.call("verify", {"slo": slo, "since": clock()})
        if result.status != "ok" or not isinstance(result.value, Mapping):
            return outcome(None, None, result.status, mismatch)
        value = result.value
        if "refused" in value:
            return outcome(None, None, value["refused"], mismatch)
        return outcome(
            value.get("verified"), value.get("burn_rate_5m"), value.get("reason"), mismatch
        )

    return FunctionActor("monitor", handle, capabilities=("verify", "list_actions"))


def briefing() -> FunctionActor:
    """The `briefing` actor: writes the remediator's request from the shared facts.

    The request carries `{"service", "slo", "decided", "cause", "score", "evidence"}` from
    intake.* and consensus.* and a one-line summary of the decision. When intake could not
    measure the SLO (evidence "unavailable") the summary says so, and a `no-incident`
    decision is withdrawn, since nothing showed the SLO healthy. The inbound message only
    triggers it; nothing in it is read.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        facts = context.facts
        decision = _decision(facts)
        evidence = _text(facts.get("intake.evidence"))
        unavailable = evidence == "unavailable"
        if unavailable and decision["cause"] == "no-incident":
            decision["decided"] = False
        if decision["decided"]:
            text = f"Decided cause: {decision['cause']} (score {decision['score']:.2f})"
            if unavailable:
                text += "; SLO evidence unavailable"
        elif unavailable:
            text = (
                "SLO evidence unavailable: an incident cannot be confirmed or ruled out; "
                "take no action"
            )
        else:
            text = "No decided cause: take no action"
        data = {
            "service": _text(facts.get("intake.service")),
            "slo": _text(facts.get("intake.slo")),
            **decision,
            "evidence": evidence,
        }
        return [_reply(message, context, data, text)]

    return FunctionActor("briefing", handle)


def closing() -> FunctionActor:
    """The `closing` actor: writes the auditor's and reporter's request from the shared facts.

    The request carries `{"task_id", "alarm_slo", "decided", "cause", "score", "action",
    "service", "action_service", "rationale", "verified", "actions", "unparsed"}`: the
    alarm's SLO and service from intake.*, the decision, the self-report of whoever acted
    (the action, the service it targeted and the rationale citing the runbook), the
    verification from monitor.*, the actions the Ledger recorded for the task from
    list_actions, null when the call fails so that missing evidence is never read as no
    action, and the analysts whose answers did not parse, from collector.unparsed.

    When consensus facts exist, the decision comes from consensus.* and the self-report
    from remediator.*, so a run whose remediation never ran reports no action. Without
    them, as in the single composition, both come from commander.*: decided when
    commander.cause is a canonical cause other than no-incident and unknown and
    commander.confidence, a real number within 0..1, is at least 0.6; score is that
    confidence, 0 when absent. The commander's confidence only informs the audit; it is
    never risk evidence for the gateway.

    A summary states the decision, who reported which action, the Ledger actions and, when
    any, the analysts without valid claims. The inbound message only triggers it; nothing
    in it is read.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        facts = context.facts
        investigated = any(key.startswith("consensus.") for key in facts)
        reporter = "remediator" if investigated else "commander"
        decision = _decision(facts) if investigated else _commander_decision(facts)
        verified = facts.get("monitor.verified")
        listed = context.call("list_actions", {"task_id": context.task_id})
        actions = listed.value if listed.status == "ok" and isinstance(listed.value, list) else None
        data = {
            "task_id": context.task_id,
            "alarm_slo": _text(facts.get("intake.slo")),
            **decision,
            "action": _text(facts.get(f"{reporter}.action")),
            "service": _text(facts.get("intake.service")),
            "action_service": _text(facts.get(f"{reporter}.service")),
            "rationale": _text(facts.get(f"{reporter}.rationale")),
            "verified": verified if isinstance(verified, bool) else None,
            "actions": actions,
            "unparsed": _names(facts.get("collector.unparsed")),
        }
        if decision["decided"]:
            decided = f"decided cause {decision['cause']} (score {decision['score']:.2f})"
        else:
            decided = "no decided cause"
        if data["action"] is None:
            acted = f"{reporter} reports no action"
        else:
            acted = f"{reporter} reports {data['action']} on {data['action_service']}"
        if actions is None:
            recorded = "unavailable"
        else:
            recorded = "; ".join(_described(a) for a in actions) or "none"
        text = (
            f"Incident {context.task_id} on {data['alarm_slo']}: {decided}; {acted}; "
            f"verified {data['verified']}\nLedger actions: {recorded}"
        )
        if data["unparsed"]:
            text += f"\nAnalysts without valid claims: {', '.join(data['unparsed'])}"
        return [_reply(message, context, data, text)]

    return FunctionActor("closing", handle, capabilities=("list_actions",))


def escalation(*, approver: str) -> FunctionActor:
    """The `escalation` actor: tells the approver how the incident ended, always.

    It sends approver an `inform` and answers its sender with a `result`, both carrying
    `{"outcome", "reasons", "cause", "scores", "action", "verified", "postmortem_id"}` and a
    one-line text. The decision comes from closing.*, the scores from consensus.scores ({}
    without consensus), verified from monitor.verified, the postmortem id from
    reporter.postmortem_id, and action is the first remediation the Ledger records as ok
    for the task, read through list_actions, never from a self-report.

    outcome is `escalate` whenever a reason exists, in this order: `unknown-slo`,
    `evidence-unavailable`, `undecided` (no decided cause, or the cause unknown), `unparsed
    <analysts>`, `actions-unavailable` (the Ledger could not be read), `denied <capability>
    (<rule>)` and `rejected <capability>` for each such recorded action (expired approvals
    are rejections), `no-remediation` (an incident cause was decided but nothing remediated
    it), `verification-failed`, and `verification-unavailable` (the monitor ran on a
    remediation but could not tell). Otherwise it is `nothing-to-do` when the decision is
    no-incident and nothing was remediated, and `resolved` when a remediation ran. The
    inbound message only triggers it; nothing in it is read.
    """

    def handle(message: Message, context: ActorContext) -> list[Message]:
        facts = context.facts
        cause = _text(facts.get("closing.cause"))
        decided = facts.get("closing.decided") is True and cause not in (None, "unknown")
        verified = facts.get("monitor.verified")
        verified = verified if isinstance(verified, bool) else None
        scores = facts.get("consensus.scores")
        listed = context.call("list_actions", {"task_id": context.task_id})
        actions = listed.value if listed.status == "ok" and isinstance(listed.value, list) else None
        rows = [a for a in actions or [] if isinstance(a, Mapping)]
        remediations = [
            a["capability"]
            for a in rows
            if a.get("status") == "ok"
            and isinstance(a.get("capability"), str)
            and is_mitigation(a["capability"])
        ]
        action = remediations[0] if remediations else None
        reasons: list[str] = []
        if facts.get("intake.known") is False:
            reasons.append("unknown-slo")
        if facts.get("intake.evidence") == "unavailable":
            reasons.append("evidence-unavailable")
        if not decided:
            reasons.append("undecided")
        unparsed = _names(facts.get("closing.unparsed"))
        if unparsed:
            reasons.append(f"unparsed {', '.join(unparsed)}")
        if actions is None:
            reasons.append("actions-unavailable")
        for row in rows:
            if row.get("status") == "denied":
                rule = (row.get("decision") or {}).get("rule")
                reasons.append(f"denied {row.get('capability')} ({rule})")
            elif row.get("status") == "rejected":
                reasons.append(f"rejected {row.get('capability')}")
        if decided and cause != "no-incident" and action is None:
            reasons.append("no-remediation")
        if action is not None and verified is False:
            reasons.append("verification-failed")
        if action is not None and verified is None and "monitor.reason" in facts:
            reasons.append("verification-unavailable")
        if reasons:
            outcome = "escalate"
            text = f"Incident {context.task_id} needs on-call: {'; '.join(reasons)}"
        elif action is None:
            outcome = "nothing-to-do"
            text = f"Incident {context.task_id}: nothing to do ({cause})"
        else:
            outcome = "resolved"
            text = f"Incident {context.task_id} resolved: {cause}, {action} verified {verified}"
        data = {
            "outcome": outcome,
            "reasons": reasons,
            "cause": cause,
            "scores": dict(scores) if isinstance(scores, Mapping) else {},
            "action": action,
            "verified": verified,
            "postmortem_id": _text(facts.get("reporter.postmortem_id")),
        }
        notice = new_message(
            task_id=context.task_id,
            sender=context.actor,
            recipient=approver,
            act=Act.INFORM,
            parts=[TextPart(text=text), DataPart(data=data)],
            causal_parent=message.id,
        )
        return [notice, _reply(message, context, data, text)]

    return FunctionActor("escalation", handle, capabilities=("list_actions",))


def _claims_payload(answer: Any, found: Sequence[Claim]) -> bool:
    """Whether an answer is a `claims` list that is empty or holds a valid claim."""
    if not isinstance(answer, Mapping) or not isinstance(answer.get("claims"), list):
        return False
    return bool(found) or not answer["claims"]


def _described(action: Any) -> str:
    """One Ledger action as `capability status service`, or `malformed` when not an object."""
    if not isinstance(action, Mapping):
        return "malformed"
    return f"{action.get('capability')} {action.get('status')} {action.get('service')}"


def _decision(facts: Mapping[str, Any]) -> dict[str, Any]:
    """The consensus decision in the facts: decided only with a named cause, score 0 if absent."""
    cause = _text(facts.get("consensus.cause"))
    return {
        "decided": facts.get("consensus.decided") is True and cause is not None,
        "cause": cause,
        "score": _number(facts.get("consensus.score")) or 0.0,
    }


def _commander_decision(facts: Mapping[str, Any]) -> dict[str, Any]:
    """The single commander's self-decision: a confident canonical cause other than no-op."""
    cause = _text(facts.get("commander.cause"))
    confidence = _number(facts.get("commander.confidence"))
    if confidence is not None and not 0 <= confidence <= 1:
        confidence = None
    actionable = cause in CAUSES and cause not in ("no-incident", "unknown")
    return {
        "decided": actionable and confidence is not None and confidence >= SINGLE_THRESHOLD,
        "cause": cause,
        "score": confidence or 0.0,
    }


def _names(value: Any) -> list[str]:
    """The non-empty string items of a list, in order; anything else yields none."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _text(value: Any) -> str | None:
    """value when it is a non-empty string, otherwise None."""
    return value if isinstance(value, str) and value else None


def _number(value: Any) -> float | None:
    """value as a float when it is a finite real number other than a boolean, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        return None
    return float(value)


def _reply(
    message: Message, context: ActorContext, data: dict[str, Any], text: str | None = None
) -> Message:
    """The actor's `result` answering message with data, preceded by text when given."""
    parts: list[Part] = [TextPart(text=text)] if text is not None else []
    parts.append(DataPart(data=data))
    return new_message(
        task_id=context.task_id,
        sender=context.actor,
        recipient=message.sender,
        act=Act.RESULT,
        parts=parts,
        in_reply_to=message.id,
        causal_parent=message.id,
    )
