"""The incident responder assembled: one registry, gateway, ledger and runtime over a World.

build_system is the single place where the stores, the World and the models meet the
actor tree. The gateway and the capabilities share one Ledger, so the track record the
gateway reads, the policy evidence it records, the actions closing lists and the timeline
all come from the same record. The decision score and urgency come from the shared facts
consensus and intake published, as the core snapshots them for the calling actor: in the
single composition no consensus score exists, so effects are assessed with likelihood C
rather than with the commander's own confidence.
"""

from collections.abc import Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from primitives.capabilities import CapabilityRegistry
from primitives.composition import Composite
from primitives.gateway import Gateway
from primitives.knowledge import KnowledgeStore
from primitives.leases import LeaseStore
from primitives.ledger import LedgerStore
from primitives.runtime import ApprovalTimings, Runtime
from primitives.watchdog import Watchdog
from pydantic import BaseModel, SkipValidation

from incident_responder.autonomy import AutonomyState
from incident_responder.capabilities import build_registry
from incident_responder.config import AppConfig, SloFile
from incident_responder.risk import ledger_risk_provider
from incident_responder.topologies import ModelFactory, RemoteFactory, build_root
from incident_responder.world import World

APPROVAL_TIMINGS = ApprovalTimings(remind_after=300, expire_after=1800)
RECURSION_LIMIT = 200


class System(BaseModel, arbitrary_types_allowed=True):
    """A wired incident responder: submit alarms and approvals to `runtime`.

    `autonomy` changes the profile the gateway applies from the next proposed action on;
    `ledger` is the record every timeline is projected from; `knowledge` holds the runbooks
    and the stored postmortems; `approver` is the human actor the gateway asks to approve.
    The stores are structural protocols, so they are accepted as given rather than checked
    by type.
    """

    root: Composite
    gateway: Gateway
    runtime: Runtime
    autonomy: AutonomyState
    registry: CapabilityRegistry
    ledger: SkipValidation[LedgerStore]
    knowledge: SkipValidation[KnowledgeStore]
    approver: str


def build_system(
    config: AppConfig,
    *,
    slos: SloFile,
    world: World,
    knowledge: KnowledgeStore,
    models: ModelFactory,
    ledger: LedgerStore,
    leases: LeaseStore,
    checkpointer: BaseCheckpointSaver,
    clock: Callable[[], float],
    remote: RemoteFactory | None = None,
    trace_id: Callable[[], str | None] | None = None,
) -> System:
    """Wire the configured composition over world into a runnable System.

    The gateway applies the configured autonomy profile, asks config.approver for approvals
    and judges risk from the caller's shared facts and the Ledger's track record; in the
    compositions with a decision process (flat and hierarchical) a remediation is denied
    until consensus decides a cause it mitigates. The
    runtime supervises the tree with the configured watchdog, reminds approvers after 300 s
    and expires approvals after 1800 s, holds task leases for config.lease_ttl (presuming a
    task abandoned after config.stale_after), scans the config.scan_limit most recently
    written tasks for ticks and pending requests, and returns the gateway's notifications to the
    on-call human through its outbox. remote builds the events analyst when the config
    serves it remotely, as build_root describes. When trace_id is given, the runtime and the
    gateway stamp every Ledger entry with the trace it returns.
    """
    autonomy = AutonomyState(config.autonomy)
    registry = build_registry(
        world=world,
        knowledge=knowledge,
        slos=slos,
        autonomy=autonomy,
        clock=clock,
        ledger=ledger,
    )
    gateway = Gateway(
        registry=registry,
        ledger=ledger,
        profile_provider=autonomy.current,
        approver=config.approver,
        risk_provider=ledger_risk_provider(
            ledger, decision_required=config.composition != "single"
        ),
        trace_id=trace_id,
    )
    root = build_root(
        config, models=models, registry=registry, slos=slos, clock=clock, remote=remote
    )
    runtime = Runtime(
        root=root,
        ledger=ledger,
        leases=leases,
        checkpointer=checkpointer,
        gateway=gateway,
        watchdog=Watchdog(
            timeout_seconds=config.watchdog_timeout, max_attempts=config.watchdog_attempts
        ),
        recursion_limit=RECURSION_LIMIT,
        timings=APPROVAL_TIMINGS,
        clock=clock,
        lease_ttl=config.lease_ttl,
        stale_after=config.stale_after,
        scan_limit=config.scan_limit,
        trace_id=trace_id,
    )
    return System(
        root=root,
        gateway=gateway,
        runtime=runtime,
        autonomy=autonomy,
        registry=registry,
        ledger=ledger,
        knowledge=knowledge,
        approver=config.approver,
    )
