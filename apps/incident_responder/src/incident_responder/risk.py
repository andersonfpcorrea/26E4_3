"""Risk evidence for the gateway: the calling node's shared facts and the Ledger's history.

The decision score and the urgency of the current task come from the shared facts the core
snapshots for the calling node, which the consensus and intake actors published; the track
record of a capability comes from earlier tasks as the Ledger recorded them. Whether the
decision backs a remediation at all comes from the cause-to-mitigation table, so a decision
score can only ever raise the likelihood of an action the decision supports.
"""

from collections.abc import Callable, Mapping
from math import isfinite
from typing import Any

from primitives.capabilities import Capability
from primitives.ledger import EntryKind, LedgerEntry, LedgerStore
from primitives.policy import Urgency
from primitives.risk import RiskContext

from incident_responder.mitigations import is_mitigation, mitigates

MONITOR = "monitor"


def _monitor_verified(entry: LedgerEntry) -> bool:
    """Whether the entry is the monitor's own verify call reporting the SLO healed.

    The gateway records the call, with the actor that made it, as it happens, so its seq
    orders it truly among the effect outcomes; the monitor's reply message is only recorded
    when the run settles. A call a human made through a Port never counts, whatever name or
    call id it carries.
    """
    payload = entry.payload
    if entry.kind is not EntryKind.CAPABILITY_CALL or payload.get("capability") != "verify":
        return False
    if payload.get("actor") != MONITOR or payload.get("human") is not False:
        return False
    result = payload.get("result")
    if not isinstance(result, Mapping) or result.get("status") != "ok":
        return False
    value = result.get("value")
    return isinstance(value, Mapping) and value.get("verified") is True


def _unit_interval(value: Any) -> float | None:
    """The value when it is a real number within 0..1, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
        return None
    if not 0 <= value <= 1:
        return None
    return float(value)


def _outcome_ok(entry: LedgerEntry, capability: str) -> bool:
    """Whether an effect outcome entry records a successful run of the capability."""
    if entry.kind is not EntryKind.EFFECT_OUTCOME or entry.payload.get("capability") != capability:
        return False
    return entry.payload.get("result", {}).get("status") == "ok"


def _verified_after_success(entries: list[LedgerEntry], capability: str) -> bool:
    """Whether a successful outcome of the capability is verified before the next outcome."""
    verifications = [e.seq for e in entries if _monitor_verified(e)]
    outcomes = [e.seq for e in entries if e.kind is EntryKind.EFFECT_OUTCOME]
    for entry in entries:
        if not _outcome_ok(entry, capability):
            continue
        following = [seq for seq in outcomes if seq > entry.seq]
        end = following[0] if following else None
        if any(entry.seq < seq and (end is None or seq < end) for seq in verifications):
            return True
    return False


def _backed(capability: str, facts: Mapping[str, Any], required: bool) -> bool | None:
    """Whether the consensus decision in facts backs the capability, None when not judged.

    Without consensus facts a mitigation is not backed when a decision is required, and not
    judged otherwise.
    """
    if not is_mitigation(capability):
        return None
    if not any(key.startswith("consensus.") for key in facts):
        return False if required else None
    cause = facts.get("consensus.cause")
    if facts.get("consensus.decided") is not True or not isinstance(cause, str):
        return False
    return mitigates(cause, capability)


def ledger_risk_provider(
    ledger: LedgerStore, *, decision_required: bool = False, scan_limit: int = 200
) -> Callable[[str, str, Capability, Mapping[str, Any]], tuple[RiskContext, Urgency]]:
    """Build a gateway risk provider from the caller's shared facts and the Ledger's history.

    A remediation (a capability of some mitigation set) is judged against the decision when
    consensus facts exist: it is backed only when `consensus.decided` is literally true and
    the cause `consensus.cause` lists the capability among its mitigations, and the
    decision score `consensus.score` counts only when it is backed; an unbacked remediation
    carries backed false, which the core policy denies. Without consensus facts a
    remediation is not backed when decision_required (compositions with a decision process,
    so nothing can remediate before consensus decides) and is not judged otherwise, as in
    the single composition; capabilities that are not remediations are never judged. An
    unjudged effect carries backed None and no decision score. Urgency comes from
    `intake.fast_burn` and `intake.budget_remaining`, as the core snapshots them for the
    calling node; a score or budget that is not a real number within 0..1 counts as absent,
    and fast burn needs a literal true. The track record is a past task where the same
    capability succeeded and the monitor's verify call then reported recovery, before any
    later effect outcome, ordered by Ledger seq.
    Actors influence it only through the facts their outputs publish and the messages the
    Ledger records.
    """

    def provide(
        task_id: str, actor: str, capability: Capability, facts: Mapping[str, Any]
    ) -> tuple[RiskContext, Urgency]:
        backed = _backed(capability.name, facts, decision_required)
        score = _unit_interval(facts.get("consensus.score")) if backed else None
        remaining = _unit_interval(facts.get("intake.budget_remaining"))
        urgency = Urgency(
            fast_burn=facts.get("intake.fast_burn") is True,
            budget_remaining=1.0 if remaining is None else remaining,
        )
        succeeded = any(
            _verified_after_success(ledger.read(past), capability.name)
            for past in ledger.task_ids(scan_limit)
        )
        context = RiskContext(decision_score=score, succeeded_before=succeeded, backed=backed)
        return context, urgency

    return provide
