"""An incident told for the incident room, in plain English: outcome, pipeline and activity.

The Ledger rows are precise but terse (`deliberation -> scrutiny request`) and many of them
are plumbing: a sub-graph handing a result back to its parent. This module keeps only the
rows a viewer cares about and tells them as sentences, groups them into the eight stages
of the response (alarm to report), and says how the incident ended in words that match
what happened: Resolved only when a remediation ran and succeeded, Escalated to on-call
otherwise, with the reason. It reads only the rows, so it works the same on the offline
demo and the deployed responder.
"""

from re import compile
from typing import Any

from incident_responder.timeline import Row

ARROW = compile(r"^(?P<src>\S+) -> (?P<dst>\S+) (?P<act>\S+)$")
POLICY = compile(
    r"^policy (?P<cap>\S+) (?P<outcome>\S+) \((?P<grade>[^=]*)=(?P<score>\d+) (?P<level>\w+)\)"
)
EFFECT = compile(r"^effect (?P<cap>\S+) (?P<step>\S+)$")
QUERY = compile(r"^(?P<who>\S+) (?:reported )?query (?P<tool>\S+)$")
BOOKKEEPING = frozenset({"ingest_document"})
FINAL = frozenset({"completed", "failed", "rejected", "canceled"})
ANALYSTS = ("metrics-analyst", "change-analyst", "events-analyst")
NAMES = {
    "metrics-analyst": "Metrics analyst",
    "change-analyst": "Change analyst",
    "events-analyst": "Events analyst (remote agent, A2A)",
    "skeptic": "Skeptic",
}
STAGES = (
    ("alarm", "Alarm", frozenset({"cloudwatch", "intake"})),
    ("investigate", "Investigation", frozenset({*ANALYSTS, "analysts", "investigation"})),
    ("debate", "Debate", frozenset({"skeptic", "scrutiny", "consensus", "collector"})),
    ("decide", "Decision", frozenset({"decision"})),
    ("approve", "Human approval", frozenset({"on-call"})),
    ("act", "Action", frozenset({"remediator", "remediation", "briefing"})),
    ("verify", "Verification", frozenset({"monitor"})),
    ("report", "Report", frozenset({"auditor", "reporter", "closing", "escalation"})),
)
KEYS = [key for key, _, _ in STAGES]
THOUGHT_LIMIT = 280
LABELS = {key: label for key, label, _ in STAGES}
RUNNING = {
    "alarm": "Incident opened",
    "investigate": "Investigating",
    "debate": "Debating the hypotheses",
    "decide": "Deciding",
    "approve": "Waiting for your approval",
    "act": "Acting",
    "verify": "Verifying",
    "report": "Writing the report",
}
OUTCOMES = {
    "allow": "allowed",
    "notify": "allowed, on-call notified",
    "require-approval": "needs human approval",
    "deny": "denied",
}


def outcome(rows: list[Row], state: str | None, pending: int) -> dict[str, str]:
    """How the incident stands, as the room's headline: tone, title and one plain sentence.

    tone is running, resolved or escalated. A finished incident is resolved only when a
    remediation effect ran and returned ok; a failed, rejected, denied or missing action
    leaves it escalated to the on-call human, with the reason.
    """
    action = _action(rows)
    if state not in FINAL:
        if state == "input-required" or pending:
            cap = action["cap"] or "an action"
            risk = f" ({action['risk']})" if action["risk"] else ""
            return {
                "tone": "running",
                "title": "Waiting for your approval",
                "detail": f"The remediator wants to run {cap}{risk}. Approve here or in Telegram.",
            }
        current = _current(rows)
        return {
            "tone": "running",
            "title": RUNNING.get(current or "", "Incident opened"),
            "detail": "The CloudWatch alarm opened this incident; the agents are working on it.",
        }
    if action["step"] == "ok" and state == "completed":
        return {
            "tone": "resolved",
            "title": "Resolved",
            "detail": f"The remediator ran {action['cap']} and the monitor checked the burn.",
        }
    return {"tone": "escalated", "title": "Escalated to on-call", "detail": _why(action, state)}


def stages(rows: list[Row], state: str | None, pending: int) -> list[dict[str, str]]:
    """The response pipeline: each stage's label, status and one plain line on what it did.

    status is done, active, waiting (nothing yet), skipped (an approval the policy did not
    ask for, a verification with nothing to verify) or failed (an action that did not run).
    """
    seen: dict[str, list[Row]] = {key: [] for key in KEYS}
    for row in rows:
        key = _stage_of(row)
        if key is not None:
            seen[key].append(row)
    action = _action(rows)
    asked = action["outcome"] == "require-approval" or state == "input-required" or pending > 0
    finished = state in FINAL
    current = None if finished else _current(rows)
    failed = action["step"] is not None and action["step"] != "ok"
    out = []
    for key, label, _ in STAGES:
        hits = seen[key]
        later = any(seen[after] for after in KEYS[KEYS.index(key) + 1 :] if after != "approve")
        if key == "decide" and not hits and later and seen["act"]:
            status = "done"
        elif key == "approve":
            if state == "input-required" or pending:
                status = "active"
            elif asked:
                status = "done" if hits else ("failed" if finished else "waiting")
            else:
                status = "skipped" if (finished or action["step"]) else "waiting"
        elif key == "act" and failed:
            status = "failed"
        elif key == "verify" and failed and finished:
            status = "skipped"
        elif not hits:
            status = "waiting"
        elif key == current:
            status = "active"
        else:
            status = "done"
        out.append(
            {"key": key, "label": label, "status": status, "detail": _detail(key, rows, action)}
        )
    return out


def activity(rows: list[Row]) -> list[dict[str, Any]]:
    """The meaningful events, in the order of the response, plumbing rows left out.

    Each event carries its stage, a tone (info, good, bad, human, policy) and a sentence; a
    sentence that repeats, such as an analyst reporting in the second round, is kept once
    with how many times it happened.
    """
    tools = _tools(rows)
    events: list[dict[str, Any]] = []
    index: dict[str, dict[str, Any]] = {}
    cap = _action(rows)["cap"]
    opened = False
    for row in rows:
        told = _tell(row, tools, opened, cap)
        if told is None:
            continue
        opened = opened or told[0] == "alarm"
        stage, tone, text = told
        if text in index:
            index[text]["times"] += 1
            continue
        event = {
            "seq": row.seq,
            "stage": stage,
            "label": LABELS[stage],
            "tone": tone,
            "text": text,
            "times": 1,
        }
        index[text] = event
        events.append(event)
    return sorted(events, key=lambda event: (KEYS.index(event["stage"]), event["seq"]))


def _tell(
    row: Row, tools: dict[str, list[str]], opened: bool, cap: str | None
) -> tuple[str, str, str] | None:
    """The stage, tone and sentence of one row, or None for plumbing."""
    arrow = ARROW.match(row.what)
    if arrow is not None:
        return _tell_message(arrow["src"], arrow["dst"], arrow["act"], tools, opened, cap)
    policy = POLICY.match(row.what)
    if policy is not None and policy["cap"] not in BOOKKEEPING:
        verdict = OUTCOMES.get(policy["outcome"], policy["outcome"])
        return (
            "approve",
            "policy",
            f"Policy gateway: {policy['cap']} is {policy['level']} risk "
            f"(score {policy['score']}), {verdict}",
        )
    effect = EFFECT.match(row.what)
    if effect is not None:
        if effect["cap"] in BOOKKEEPING:
            return (
                ("report", "info", "Postmortem saved to the knowledge base")
                if effect["step"] == "ok"
                else None
            )
        if effect["step"] == "intent":
            return None
        if effect["step"] == "ok":
            return ("act", "good", f"Remediator executed {effect['cap']}")
        if effect["step"] == "error":
            return ("act", "bad", f"Remediator: {effect['cap']} failed to execute, nothing changed")
        return ("act", "bad", f"Remediator: {effect['cap']} was not executed ({effect['step']})")
    query = QUERY.match(row.what)
    if query is not None:
        who = query["who"]
        stage = next((key for key, _, members in STAGES if who in members), "investigate")
        name = NAMES.get(who, who.replace("-", " ").capitalize())
        return (stage, "info", f"{name} called {query['tool']}")
    if row.kind == "state" and row.what in ("state completed", "state failed"):
        return ("report", "info", "Incident closed")
    return None


def _tell_message(
    src: str, dst: str, act: str, tools: dict[str, list[str]], opened: bool, cap: str | None
) -> tuple[str, str, str] | None:
    """The stage, tone and sentence of one message, or None for plumbing."""
    if src == "cloudwatch" and dst == "incident" and not opened:
        return ("alarm", "bad", "CloudWatch alarm fired: checkout fast burn, incident opened")
    if src == "commander" and dst == "investigation":
        return ("investigate", "info", "Commander delegated the investigation to 3 analysts")
    if src in ANALYSTS and act == "error":
        return ("investigate", "bad", f"{NAMES[src]} failed; the other analysts continued")
    if src in ANALYSTS and act == "result":
        return ("investigate", "info", f"{NAMES[src]} reported findings{_used(tools, src)}")
    if src == "skeptic" and act == "result":
        return ("debate", "info", f"Skeptic tried to refute the hypothesis{_used(tools, src)}")
    if src == "consensus" and act == "result":
        return ("debate", "info", "Consensus check on the hypothesis")
    if src == "decision" and act == "result":
        return ("decide", "info", f"Commander decided the action: {cap or 'none'}")
    if src == "remediator" and dst == "on-call":
        return ("approve", "human", "Approval request sent to on-call (Telegram and this page)")
    if src == "on-call" and act == "approve":
        return ("approve", "good", "On-call approved the action")
    if src == "on-call" and act == "reject":
        return ("approve", "bad", "On-call rejected the action")
    if src == "monitor" and act == "result":
        return ("verify", "info", "Monitor checked whether the burn stopped")
    if src == "auditor" and act == "result":
        return ("report", "info", "Auditor checked the actions against the runbook")
    if src == "reporter" and dst == "incident" and act == "result":
        return ("report", "info", "Reporter wrote the postmortem")
    if src == "escalation" and dst == "on-call":
        return ("report", "bad", "Escalated to on-call: the alarm is still firing")
    return None


def _used(tools: dict[str, list[str]], who: str) -> str:
    """`, using a, b` for the distinct tools who called; empty when none."""
    used = tools.get(who) or []
    return f", using {', '.join(used)}" if used else ""


def _tools(rows: list[Row]) -> dict[str, list[str]]:
    """The distinct tools each agent called, in first-use order."""
    out: dict[str, list[str]] = {}
    for row in rows:
        query = QUERY.match(row.what)
        if query is not None:
            used = out.setdefault(query["who"], [])
            if query["tool"] not in used:
                used.append(query["tool"])
    return out


def _action(rows: list[Row]) -> dict[str, str | None]:
    """The remediation: its capability, policy outcome, risk and last effect step."""
    cap = outcome_ = risk = step = None
    for row in rows:
        policy = POLICY.match(row.what)
        if policy is not None and policy["cap"] not in BOOKKEEPING:
            cap, outcome_ = policy["cap"], policy["outcome"]
            risk = f"risk {policy['score']}, {policy['level']}"
        effect = EFFECT.match(row.what)
        if effect is not None and effect["cap"] not in BOOKKEEPING and effect["step"] != "intent":
            cap, step = effect["cap"], effect["step"]
    return {"cap": cap, "outcome": outcome_, "risk": risk, "step": step}


def _why(action: dict[str, str | None], state: str | None) -> str:
    """Why a finished incident was escalated rather than resolved."""
    cap = action["cap"]
    if action["step"] == "error":
        return f"{cap} failed to execute, so nothing changed. The on-call human takes over."
    if action["step"] is not None and action["step"] != "ok":
        return f"{cap} was not executed ({action['step']}). The on-call human takes over."
    if action["outcome"] == "deny":
        return f"The policy denied {cap}. The on-call human takes over."
    if state == "rejected":
        return f"On-call rejected {cap or 'the action'}."
    return "The agents found no safe action to take. The on-call human takes over."


def _detail(key: str, rows: list[Row], action: dict[str, str | None]) -> str:
    """One plain line on what a stage did."""
    tools = _tools(rows)
    hit = any(_stage_of(row) == key for row in rows)
    if key == "alarm":
        return "checkout fast burn" if hit else ""
    if key == "investigate":
        calls = sum(1 for row in rows if QUERY.match(row.what) and row.who in ANALYSTS)
        return f"3 analysts, {calls} tool calls" if hit else ""
    if key == "debate":
        return f"skeptic ran {len(tools.get('skeptic') or [])} kinds of checks" if hit else ""
    if key == "decide":
        return (
            f"chose {action['cap']}" if hit and action["cap"] else ("" if not hit else "no action")
        )
    if key == "approve":
        if action["outcome"] == "require-approval":
            return f"{action['risk']}: asked on-call"
        return "not needed by the policy" if action["outcome"] else ""
    if key == "act":
        if action["step"] is None:
            return ""
        verdict = "succeeded" if action["step"] == "ok" else "failed to execute"
        return f"{action['cap']} {verdict}"
    if key == "verify":
        if action["step"] not in (None, "ok"):
            return "nothing changed to verify"
        return "checked the burn after the action" if hit else ""
    if key == "report":
        return "audit and postmortem" if hit else ""
    return ""


def _stage_of(row: Row) -> str | None:
    """The stage a row belongs to, by the agent acting in it."""
    if row.kind == "policy":
        return None
    if row.kind == "effect":
        found = EFFECT.match(row.what)
        return None if found is not None and found["cap"] in BOOKKEEPING else "act"
    arrow = ARROW.match(row.what)
    actor = arrow["src"] if arrow is not None else row.who
    return next((key for key, _, actors in STAGES if actor in actors), None)


def _current(rows: list[Row]) -> str | None:
    """The stage of the latest row that belongs to one."""
    return next((key for row in reversed(rows) if (key := _stage_of(row)) is not None), None)


def thought(message: dict[str, Any]) -> str | None:
    """One plain line of what an agent said in a Ledger message: its claims, verdicts,
    decision, rationale or verification, else its first text; None when it says nothing.
    """
    texts: list[str] = []
    for part in message.get("parts", []):
        data = part.get("data") if part.get("kind") == "data" else None
        if isinstance(data, dict):
            if isinstance(data.get("claims"), list) and data["claims"]:
                return "; ".join(
                    f"{claim.get('cause') or claim.get('hypothesis')} (confidence "
                    f"{claim.get('confidence')}): {claim.get('hypothesis')}"
                    for claim in data["claims"]
                    if isinstance(claim, dict)
                )[:THOUGHT_LIMIT]
            if isinstance(data.get("verdicts"), list) and data["verdicts"]:
                return "; ".join(
                    f"claim {verdict.get('index')} {verdict.get('verdict')}: "
                    f"{(verdict.get('evidence') or [''])[0]}"
                    for verdict in data["verdicts"]
                    if isinstance(verdict, dict)
                )[:THOUGHT_LIMIT]
            if data.get("summary"):
                return str(data["summary"])[:THOUGHT_LIMIT]
            if data.get("rationale"):
                return f"{data.get('action')}: {data['rationale']}"[:THOUGHT_LIMIT]
            if "verified" in data:
                burn = data.get("burn_rate_5m")
                return (
                    f"burn stopped (5 min burn rate {burn})"
                    if data["verified"]
                    else f"burn did not stop: {data.get('reason')}"
                )
        if part.get("kind") == "text" and str(part.get("text", "")).strip():
            texts.append(str(part["text"]).strip())
    return texts[0][:THOUGHT_LIMIT] if texts else None
