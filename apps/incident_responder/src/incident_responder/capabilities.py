"""The incident responder's domain capabilities: what its actors may read and change.

Every capability is a closure over one World, knowledge store, SLO file, autonomy state and
clock, so the same registry runs against the simulation or a deployed service. Results are
plain JSON values. Effects only touch services that own an SLO; any other target is refused
with `{"refused": "unknown-service"}` and nothing changes. An SLO name that is not defined is
refused with `{"refused": "unknown-slo"}`.

Inputs are bounded so one call cannot scan an unbounded slice of events, and agent-written
documents land in their own namespace so they cannot poison the shipped corpus. When a Ledger
is given, list_actions reads back what the gateway recorded about a task's effects, so an
auditor can compare an agent's own account of its actions with the record.
"""

from collections.abc import Callable
from typing import Any, Literal, Self

from primitives.capabilities import (
    Capability,
    CapabilityRegistry,
    EffectProfile,
    Mode,
    Reach,
    capability,
)
from primitives.knowledge import KnowledgeStore
from primitives.ledger import EntryKind, LedgerEntry, LedgerStore
from primitives.messages import Act
from pydantic import BaseModel, Field, model_validator

from incident_responder.autonomy import AutonomyState
from incident_responder.bubbleup import bubbleup
from incident_responder.budget import SLOW_BURN, Counts, budget_status, burn_rate
from incident_responder.config import SloFile, SloSpec
from incident_responder.corpus import agent_document
from incident_responder.world import DIMENSIONS, World

UNKNOWN_SERVICE = {"refused": "unknown-service"}
UNKNOWN_SLO = {"refused": "unknown-slo"}
RAISE_REFUSED = {"refused": "autonomy-raise-requires-human"}
MAX_QUERY_SECONDS = 6 * 3600
MAX_WINDOW_MINUTES = 1440
SCAN_LIMIT = 100_000
TOP_CONTRIBUTIONS = 5
VERIFY_MINUTES = 5
MAX_DOCUMENT_CHARACTERS = 50_000


class QueryEventsInput(BaseModel):
    """A slice of wide events: a time range, exact-match filters and optional grouping.

    Filters and groups name wide-event dimensions only, so every world refuses the same
    unknown fields.
    """

    start: float
    end: float
    filters: dict[str, str] = {}
    group_by: list[str] = []
    limit: int = Field(default=200, ge=1, le=1000)

    @model_validator(mode="after")
    def _known_fields(self) -> Self:
        unknown = sorted((set(self.filters) | set(self.group_by)) - set(DIMENSIONS))
        if unknown:
            raise ValueError(f"unknown event field {unknown[0]!r} (known: {', '.join(DIMENSIONS)})")
        return self

    @model_validator(mode="after")
    def _bounded_range(self) -> Self:
        if self.end <= self.start:
            raise ValueError("end must be after start")
        if self.end - self.start > MAX_QUERY_SECONDS:
            raise ValueError("time range must span at most 6 hours")
        return self


class SloInput(BaseModel):
    """The name of one defined SLO."""

    slo: str


class BubbleUpInput(BaseModel):
    """An SLO and the anomaly and baseline window lengths in minutes."""

    slo: str
    anomaly_minutes: int = Field(default=30, ge=1, le=MAX_WINDOW_MINUTES)
    baseline_minutes: int = Field(default=120, ge=1, le=MAX_WINDOW_MINUTES)


class ServiceInput(BaseModel):
    """The name of one service."""

    service: str


class SearchKnowledgeInput(BaseModel):
    """A free-text question for the runbook and postmortem corpus."""

    query: str
    k: int = Field(default=3, ge=1, le=20)


class VerifyInput(BaseModel):
    """An SLO and the instant a remediation took effect."""

    slo: str
    since: float


class IngestDocumentInput(BaseModel):
    """A postmortem written by an agent, stored under the agent namespace."""

    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_DOCUMENT_CHARACTERS)


class DeployFreezeInput(BaseModel):
    """Whether to block new deploys of a service."""

    service: str
    on: bool


class SetFlagInput(BaseModel):
    """A feature flag of a service and its new value."""

    service: str
    flag: str
    value: bool


class SetConcurrencyInput(BaseModel):
    """A new cap on a service's concurrent executions."""

    service: str
    value: int = Field(ge=0)


class ListActionsInput(BaseModel):
    """The task whose recorded effects to list."""

    task_id: str


class SetAutonomyInput(BaseModel):
    """The autonomy profile the gateway should apply from now on."""

    profile: Literal["cautious", "balanced", "bold"]


def build_registry(
    *,
    world: World,
    knowledge: KnowledgeStore,
    slos: SloFile,
    autonomy: AutonomyState,
    clock: Callable[[], float],
    ledger: LedgerStore | None = None,
) -> CapabilityRegistry:
    """Build the registry of query and effect capabilities over one World.

    list_actions reads ledger, the one the gateway writes; without it every task has no
    recorded action.

    Effect metadata follows the risk model: ingest_document 1/single, deploy_freeze
    2/service, set_flag and set_concurrency 3/service, rollback 4/all, set_autonomy
    3/single; all reversible. set_autonomy only lowers tolerance: raising it is a direct
    operator action outside this registry.
    """
    services = frozenset(spec.service for spec in slos.slos)

    def spec_of(name: str) -> SloSpec | None:
        try:
            return slos.get(name)
        except KeyError:
            return None

    def events_of(spec: SloSpec, start: float, end: float) -> list[dict[str, Any]]:
        return world.events.query(
            start=start, end=end, filters={"endpoint": spec.endpoint}, limit=SCAN_LIMIT
        )

    @capability(
        name="query_events",
        description=(
            "Read wide events in [start, end) matching exact-value filters. With group_by, "
            "returns one row per group with a count, largest first. At most `limit` rows."
        ),
        mode=Mode.QUERY,
    )
    def query_events(request: QueryEventsInput) -> list[dict[str, Any]]:
        return world.events.query(
            start=request.start,
            end=request.end,
            filters=request.filters,
            group_by=request.group_by,
            limit=request.limit,
        )[: request.limit]

    @capability(
        name="bubbleup",
        description=(
            "Rank the dimension values most over-represented in the SLO's bad events of the "
            "last anomaly_minutes compared with all its events in the baseline_minutes before."
        ),
        mode=Mode.QUERY,
    )
    def bubbleup_capability(request: BubbleUpInput) -> list[dict[str, Any]] | dict[str, str]:
        spec = spec_of(request.slo)
        if spec is None:
            return dict(UNKNOWN_SLO)
        now = clock()
        split = now - request.anomaly_minutes * 60
        anomaly = [e for e in events_of(spec, split, now) if not spec.is_good(e)]
        baseline = events_of(spec, split - request.baseline_minutes * 60, split)
        found = bubbleup(anomaly, baseline, DIMENSIONS, top=TOP_CONTRIBUTIONS)
        return [c.model_dump(mode="json") for c in found]

    @capability(
        name="query_metrics",
        description=(
            "Good and total request counts of an SLO over its window and the 1h, 5m, 6h and "
            "30m alerting windows ending now."
        ),
        mode=Mode.QUERY,
    )
    def query_metrics(request: SloInput) -> dict[str, Any]:
        spec = spec_of(request.slo)
        if spec is None:
            return dict(UNKNOWN_SLO)
        return world.metrics.counts(spec, clock()).model_dump(mode="json")

    @capability(
        name="budget_status",
        description=(
            "Error budget remaining, burn rates per window, fast and slow burn alerts and "
            "hours to exhaustion of an SLO now."
        ),
        mode=Mode.QUERY,
    )
    def budget_status_capability(request: SloInput) -> dict[str, Any]:
        spec = spec_of(request.slo)
        if spec is None:
            return dict(UNKNOWN_SLO)
        return budget_status(spec, world.metrics.counts(spec, clock())).model_dump(mode="json")

    @capability(
        name="list_deploys",
        description="The latest deploys of a service, newest first.",
        mode=Mode.QUERY,
    )
    def list_deploys(request: ServiceInput) -> list[dict[str, Any]]:
        return [d.model_dump(mode="json") for d in world.deploys.history(request.service)]

    @capability(
        name="get_flags",
        description="Every feature flag of a service with its current value.",
        mode=Mode.QUERY,
    )
    def get_flags(request: ServiceInput) -> dict[str, Any]:
        return dict(world.flags.get(request.service))

    @capability(
        name="search_knowledge",
        description="Search runbooks and past postmortems; returns the k most relevant passages.",
        mode=Mode.QUERY,
    )
    def search_knowledge(request: SearchKnowledgeInput) -> list[dict[str, Any]]:
        return [p.model_dump(mode="json") for p in knowledge.search(request.query, request.k)]

    @capability(
        name="verify",
        description=(
            "Check a remediation: the SLO's burn rate over the 5 minutes from `since`; "
            "verified when it is below the slow-burn threshold of 6. Without data, "
            "verified is false with reason no-data, or not-yet before the 5 minutes pass."
        ),
        mode=Mode.QUERY,
    )
    def verify(request: VerifyInput) -> dict[str, Any]:
        spec = spec_of(request.slo)
        if spec is None:
            return dict(UNKNOWN_SLO)
        until = request.since + VERIFY_MINUTES * 60
        counts: Counts
        if world.verifier is not None:
            counts = world.verifier.verify(spec, request.since, VERIFY_MINUTES)
        elif until > clock():
            return {"verified": False, "reason": "not-yet"}
        else:
            counts = world.metrics.counts(spec, until).m5
        if counts.total == 0:
            return {"verified": False, "reason": "no-data"}
        rate = burn_rate(counts, spec.target)
        return {"burn_rate_5m": rate, "verified": rate < SLOW_BURN}

    @capability(
        name="list_actions",
        description=(
            "The effects the gateway recorded for a task, in order. Each row has capability, "
            "service (null when the effect never started), status (ok, refused, error, "
            "denied, rejected, approved or pending), decision ({outcome, rule} or null) and "
            "detail (the refusal, error, or approver reply id)."
        ),
        mode=Mode.QUERY,
    )
    def list_actions(request: ListActionsInput) -> list[dict[str, Any]]:
        if ledger is None:
            return []
        return _recorded_actions(ledger.read(request.task_id))

    @capability(
        name="ingest_document",
        description=(
            "Store a postmortem you wrote in the knowledge corpus, as `agent/<id>`. "
            "It never replaces shipped runbooks or postmortems."
        ),
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=1, reach=Reach.SINGLE, reversible=True),
    )
    def ingest_document(request: IngestDocumentInput) -> dict[str, Any]:
        document = agent_document(request.id, request.text)
        return {"id": document.id, "chunks": knowledge.ingest(document)}

    @capability(
        name="deploy_freeze",
        description="Block (on=true) or allow (on=false) new deploys of a service.",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=2, reach=Reach.SERVICE, reversible=True),
    )
    def deploy_freeze(request: DeployFreezeInput) -> dict[str, Any]:
        if request.service not in services:
            return dict(UNKNOWN_SERVICE)
        world.controls.freeze(request.service, request.on)
        return {"service": request.service, "frozen": request.on}

    @capability(
        name="set_flag",
        description="Turn a feature flag of a service on or off from now on.",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SERVICE, reversible=True),
    )
    def set_flag(request: SetFlagInput) -> dict[str, Any]:
        if request.service not in services:
            return dict(UNKNOWN_SERVICE)
        world.flags.set(request.service, request.flag, request.value)
        return {"service": request.service, "flag": request.flag, "value": request.value}

    @capability(
        name="set_concurrency",
        description="Cap a service's concurrent executions from now on.",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SERVICE, reversible=True),
    )
    def set_concurrency(request: SetConcurrencyInput) -> dict[str, Any]:
        if request.service not in services:
            return dict(UNKNOWN_SERVICE)
        world.controls.set_concurrency(request.service, request.value)
        return {"service": request.service, "concurrency": request.value}

    @capability(
        name="rollback",
        description="Roll a service back to its previous good deploy; returns the deploy serving.",
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=4, reach=Reach.ALL, reversible=True),
    )
    def rollback(request: ServiceInput) -> dict[str, Any]:
        if request.service not in services:
            return dict(UNKNOWN_SERVICE)
        return world.deploys.rollback(request.service).model_dump(mode="json")

    @capability(
        name="set_autonomy",
        description=(
            "Lower the autonomy profile (bold > balanced > cautious) applied to actions. "
            "Raising it is refused: only the on-call human can grant more autonomy."
        ),
        mode=Mode.EFFECT,
        effect=EffectProfile(severity=3, reach=Reach.SINGLE, reversible=True),
    )
    def set_autonomy(request: SetAutonomyInput) -> dict[str, Any]:
        previous = autonomy.lower(request.profile)
        if previous is None:
            return dict(RAISE_REFUSED)
        return {"previous": previous, "current": request.profile}

    capabilities: tuple[Capability, ...] = (
        query_events,
        bubbleup_capability,
        query_metrics,
        budget_status_capability,
        list_deploys,
        get_flags,
        search_knowledge,
        verify,
        list_actions,
        ingest_document,
        deploy_freeze,
        set_flag,
        set_concurrency,
        rollback,
        set_autonomy,
    )
    return CapabilityRegistry(capabilities)


def _recorded_actions(entries: list[LedgerEntry]) -> list[dict[str, Any]]:
    """The effect attempts in a task's Ledger entries, one per call, in order of first record.

    The gateway records a policy decision for every effect it decides, an intent with the
    arguments before it runs one and an outcome after, so a call is listed from its decision
    or its outcome. service is the intent's `service` argument, null without an intent.
    status is the outcome's, except refused (detail being the refusal) when the handler
    returned a domain refusal `{"refused": ...}`. Without an outcome it is denied when the
    decision denied it; rejected or approved when the approver answered (detail being the
    reply id) and no intent followed; error when an intent has no outcome; and pending while
    it awaits approval. decision is `{"outcome", "rule"}` of the outcome's decision, else of
    the latest recorded one, else null.
    """
    calls: dict[str, dict[str, Any]] = {}

    def slot(call_id: Any) -> dict[str, Any] | None:
        if not isinstance(call_id, str):
            return None
        return calls.setdefault(call_id, {})

    for entry in entries:
        payload = entry.payload
        if entry.kind is EntryKind.MESSAGE:
            key = entry.dedupe_key or ""
            act = payload.get("act")
            if key.startswith("reply:") and act in (Act.APPROVE.value, Act.REJECT.value):
                found = slot(key.removeprefix("reply:"))
                if found is not None:
                    found["reply"] = (act, payload.get("id"))
            continue
        found = slot(payload.get("call_id"))
        if found is None:
            continue
        if entry.kind is EntryKind.POLICY and isinstance(payload.get("decision"), dict):
            found["decision"] = payload["decision"]
        elif entry.kind is EntryKind.EFFECT_INTENT:
            args = payload.get("args")
            found["intent"] = args if isinstance(args, dict) else {}
        elif entry.kind is EntryKind.EFFECT_OUTCOME and isinstance(payload.get("result"), dict):
            found["capability"] = payload.get("capability")
            found["result"] = payload["result"]
    return [_action(found) for found in calls.values() if "decision" in found or "result" in found]


def _action(found: dict[str, Any]) -> dict[str, Any]:
    """One listed action from what the Ledger recorded about its call."""
    result = found.get("result")
    recorded = found.get("decision")
    decision = result.get("decision") if result is not None else None
    if not isinstance(decision, dict):
        decision = recorded
    capability = found.get("capability") or (recorded or {}).get("capability")
    outcome = decision.get("outcome") if decision is not None else None
    intent = found.get("intent")
    service = intent.get("service") if intent is not None else None
    detail = None
    if result is not None:
        status = result.get("status")
        detail = result.get("detail")
        value = result.get("value")
        if status == "ok" and isinstance(value, dict) and "refused" in value:
            status = "refused"
            detail = value["refused"]
    elif outcome == "deny":
        status = "denied"
    elif intent is not None:
        status = "error"
        detail = "intent-without-outcome"
    elif "reply" in found:
        act, detail = found["reply"]
        status = "rejected" if act == Act.REJECT.value else "approved"
    else:
        status = "pending"
    return {
        "capability": capability,
        "service": service if isinstance(service, str) else None,
        "status": status,
        "decision": (
            {"outcome": outcome, "rule": decision.get("rule")} if decision is not None else None
        ),
        "detail": detail,
    }
