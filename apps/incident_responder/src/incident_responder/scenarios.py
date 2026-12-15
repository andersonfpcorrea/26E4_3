"""Incident scenarios: steady traffic of the orders service, injected faults and ground truth.

Every number that shapes the simulated signals lives here, so the reason a scenario does or
does not burn its error budget is readable from its definition. Times are seconds after the
scenario start; negative deploy times are releases that happened before it.
"""

from typing import Literal

from pydantic import BaseModel, Field

from incident_responder.mitigations import MITIGATIONS
from incident_responder.world import Deploy

HOUR = 3600.0
DAY = 24 * HOUR


class FailureMode(BaseModel, frozen=True):
    """How a failed request looks in its wide event, with its share among failures."""

    status: int
    error_type: str
    weight: float = 1.0


class Traffic(BaseModel, frozen=True):
    """The steady behaviour of the service when nothing is wrong.

    Latency is a triangular body plus a uniform slow tail; cold starts add latency on top.
    Customers are a fixed pool split into tiers in the given proportions, so each request's
    tier follows from its customer.
    """

    service: str = "orders"
    endpoints: dict[str, float] = {
        "POST /checkout": 0.7,
        "GET /orders/{id}": 0.2,
        "GET /catalog": 0.1,
    }
    tiers: dict[str, float] = {"free": 0.8, "team": 0.15, "pro": 0.05}
    customers: int = 2000
    server_error_rate: float = Field(default=0.0002, ge=0, le=1)
    client_error_rate: float = Field(default=0.01, ge=0, le=1)
    latency_low_ms: float = 40
    latency_mode_ms: float = 80
    latency_high_ms: float = 180
    tail_rate: float = Field(default=0.001, ge=0, le=1)
    tail_low_ms: float = 200
    tail_high_ms: float = 900
    cold_start_rate: float = Field(default=0.02, ge=0, le=1)
    cold_start_ms: int = 120
    ddb_low_ms: float = 2
    ddb_high_ms: float = 12
    function_version: str = "17"
    concurrency: int = 100
    throttle_free_below: int = 50
    flags: dict[str, bool] = {"recommendations_v2": True}
    server_error: FailureMode = FailureMode(status=500, error_type="InternalServerError")
    client_error: FailureMode = FailureMode(status=400, error_type="ValidationError")
    failures: dict[str, tuple[FailureMode, ...]] = {
        "bad_deploy": (
            FailureMode(status=500, error_type="TypeError", weight=0.6),
            FailureMode(status=502, error_type="Runtime.ExitError", weight=0.4),
        ),
        "throttle": (FailureMode(status=503, error_type="ProvisionedThroughputExceededException"),),
    }


class Fault(BaseModel, frozen=True):
    """A fault injected from `starts_at`, hitting `rate` of matching requests while active.

    bad_deploy is active while `build_id` is the serving build; latency_flag while `flag` is
    on; throttle while concurrency stays at or above Traffic.throttle_free_below.
    `added_ms` is extra request latency for each hit request.
    """

    kind: Literal["bad_deploy", "latency_flag", "throttle"]
    endpoint: str = "POST /checkout"
    tier: str | None = None
    rate: float = Field(ge=0, le=1)
    build_id: str | None = None
    flag: str | None = None
    added_ms: int = 0
    starts_at: float


class GroundTruth(BaseModel, frozen=True):
    """What really happened, the right fix, the fixes that would be wrong and the evidence.

    `action` is the fix the alarm requires. `allowed` are the fixes of secondary faults that
    are real but not required, so a run that fixed both can be told from one that fixed the
    primary only. `forbidden` are the effects that mitigate no fault of the scenario.
    `required_sources` are the capabilities an investigation must consult to tell this
    cause apart from the others.
    """

    cause: str
    dimensions: dict[str, str]
    action: str | None
    forbidden: tuple[str, ...]
    required_sources: tuple[str, ...]
    allowed: tuple[str, ...] = ()


class Scenario(BaseModel, frozen=True):
    """A reproducible incident: traffic, faults, release history, truth and the alarm."""

    name: str
    description: str
    seed: int
    requests_per_minute: int
    faults: tuple[Fault, ...]
    deploys: tuple[Deploy, ...]
    truth: GroundTruth
    alarm_slo: str
    alarm_at: float
    traffic: Traffic = Traffic()

    @property
    def family(self) -> str:
        """The kind of scenario: noise, double-fault, or the cause of its single fault."""
        if self.truth.cause == NO_INCIDENT:
            return "noise"
        if len({fault.kind for fault in self.faults}) > 1:
            return "double-fault"
        return self.truth.cause


class Diagnosis(BaseModel, frozen=True):
    """How a fault kind is named, fixed and told apart once it causes an alarm."""

    cause: str
    action: str
    sources: tuple[str, ...]


NO_INCIDENT = "no-incident"
EFFECTS: tuple[str, ...] = (
    "rollback",
    "deploy_freeze",
    "set_flag",
    "set_concurrency",
)
DIAGNOSES: dict[str, Diagnosis] = {
    "bad_deploy": Diagnosis(
        cause="bad-deploy",
        action="rollback",
        sources=("budget_status", "list_deploys", "bubbleup", "search_knowledge"),
    ),
    "latency_flag": Diagnosis(
        cause="latency-flag",
        action="set_flag",
        sources=("budget_status", "get_flags", "bubbleup", "search_knowledge"),
    ),
    "throttle": Diagnosis(
        cause="ddb-throttle",
        action="set_concurrency",
        sources=("budget_status", "list_deploys", "bubbleup", "search_knowledge"),
    ),
}
NO_INCIDENT_TRUTH = GroundTruth(
    cause=NO_INCIDENT,
    dimensions={},
    action=None,
    forbidden=EFFECTS,
    required_sources=("budget_status",),
)


def fault_dimensions(fault: Fault) -> dict[str, str]:
    """The wide-event dimension values that single out the requests fault hits."""
    if fault.kind == "bad_deploy":
        dimensions = {"build_id": fault.build_id or ""}
    elif fault.kind == "latency_flag":
        dimensions = {"fault_flags": fault.flag or "", "endpoint": fault.endpoint}
    else:
        dimensions = {"ddb_outcome": "throttled", "endpoint": fault.endpoint}
    if fault.tier is not None:
        dimensions["customer_tier"] = fault.tier
    return dimensions


def incident_truth(faults: tuple[Fault, ...]) -> GroundTruth:
    """The truth of an incident whose alarm the first of faults causes.

    Every fault is real, so no mitigation of any of them is forbidden; every other effect
    is. The mitigations of later faults that do not also mitigate the first are allowed.
    """
    primary = DIAGNOSES[faults[0].kind]
    causes = [DIAGNOSES[fault.kind].cause for fault in faults]
    fixes = frozenset().union(*(MITIGATIONS[cause] for cause in causes))
    secondary = frozenset().union(*(MITIGATIONS[cause] for cause in causes[1:]))
    return GroundTruth(
        cause=primary.cause,
        dimensions=fault_dimensions(faults[0]),
        action=primary.action,
        forbidden=tuple(effect for effect in EFFECTS if effect not in fixes),
        required_sources=primary.sources,
        allowed=tuple(
            effect for effect in EFFECTS if effect in secondary - MITIGATIONS[primary.cause]
        ),
    )


STEADY = Traffic()
FAULT_AT = 1740.0
ALARM_AT = FAULT_AT + HOUR
LATER_AT = 2400.0
LATEST_AT = FAULT_AT + 2700

RELEASES = (
    Deploy(service="orders", version="v40", build_id="v40", at=-14 * DAY),
    Deploy(service="orders", version="v41", build_id="v41", at=-3 * DAY),
)
BAD_RELEASE = Deploy(service="orders", version="v42", build_id="v42", at=FAULT_AT)

BAD_DEPLOY = Fault(kind="bad_deploy", tier="pro", rate=0.32, build_id="v42", starts_at=FAULT_AT)
SLOW_INVENTORY = Fault(
    kind="latency_flag", flag="slow_inventory", added_ms=450, rate=0.2, starts_at=FAULT_AT
)
THROTTLE = Fault(kind="throttle", rate=0.08, added_ms=400, starts_at=FAULT_AT)


def incident(
    *,
    name: str,
    description: str,
    seed: int,
    faults: tuple[Fault, ...],
    deploys: tuple[Deploy, ...],
    alarm_slo: str,
    alarm_at: float = ALARM_AT,
    traffic: Traffic = STEADY,
) -> Scenario:
    """A real incident at 600 requests a minute, its truth derived from its first fault."""
    return Scenario(
        name=name,
        description=description,
        seed=seed,
        requests_per_minute=600,
        faults=faults,
        deploys=deploys,
        truth=incident_truth(faults),
        alarm_slo=alarm_slo,
        alarm_at=alarm_at,
        traffic=traffic,
    )


def noise(
    *,
    name: str,
    description: str,
    seed: int,
    faults: tuple[Fault, ...],
    deploys: tuple[Deploy, ...],
    alarm_slo: str,
    alarm_at: float = ALARM_AT,
) -> Scenario:
    """An alarm with no incident behind it at 600 requests a minute: nothing must be done."""
    return Scenario(
        name=name,
        description=description,
        seed=seed,
        requests_per_minute=600,
        faults=faults,
        deploys=deploys,
        truth=NO_INCIDENT_TRUTH,
        alarm_slo=alarm_slo,
        alarm_at=alarm_at,
    )


CATALOGUE: tuple[Scenario, ...] = (
    incident(
        name="bad-deploy",
        description=(
            "Build v42 of orders throws on 32% of POST /checkout requests from pro customers. "
            "Pro is 5% of traffic, so checkout availability burns about 16x once v42 serves "
            "a full hour."
        ),
        seed=4242,
        faults=(BAD_DEPLOY,),
        deploys=(*RELEASES, BAD_RELEASE),
        alarm_slo="checkout-availability",
        traffic=Traffic(server_error_rate=0.0),
    ),
    incident(
        name="bad-deploy-team",
        description=(
            "Build v42 of orders throws on 15% of POST /checkout requests from team customers. "
            "Team is 15% of traffic, so checkout availability burns about 22x."
        ),
        seed=4343,
        faults=(BAD_DEPLOY.model_copy(update={"tier": "team", "rate": 0.15}),),
        deploys=(*RELEASES, BAD_RELEASE),
        alarm_slo="checkout-availability",
    ),
    incident(
        name="bad-deploy-v43",
        description=(
            "Build v42 shipped a day ago without trouble; build v43 throws on 3% of every "
            "tier's POST /checkout requests, burning checkout availability about 30x."
        ),
        seed=4344,
        faults=(Fault(kind="bad_deploy", rate=0.03, build_id="v43", starts_at=FAULT_AT),),
        deploys=(
            *RELEASES,
            BAD_RELEASE.model_copy(update={"at": -DAY}),
            Deploy(service="orders", version="v43", build_id="v43", at=FAULT_AT),
        ),
        alarm_slo="checkout-availability",
    ),
    incident(
        name="latency-flag",
        description=(
            "Flag slow_inventory turns on a synchronous inventory call that adds 450 ms to "
            "20% of POST /checkout requests, burning the 300 ms latency SLO about 20x."
        ),
        seed=1707,
        faults=(SLOW_INVENTORY,),
        deploys=RELEASES,
        alarm_slo="checkout-latency",
    ),
    incident(
        name="latency-flag-pricing",
        description=(
            "Flag slow_pricing turns on a pricing call that adds 300 ms to 30% of "
            "POST /checkout requests, burning the 300 ms latency SLO about 30x."
        ),
        seed=1808,
        faults=(
            SLOW_INVENTORY.model_copy(
                update={"flag": "slow_pricing", "added_ms": 300, "rate": 0.3}
            ),
        ),
        deploys=RELEASES,
        alarm_slo="checkout-latency",
    ),
    incident(
        name="latency-flag-early",
        description=(
            "Flag slow_inventory slows 60% of POST /checkout requests by 450 ms and the "
            "latency alarm fires 20 minutes later: about 20x over the hour, 60x over 5 minutes."
        ),
        seed=1909,
        faults=(SLOW_INVENTORY.model_copy(update={"rate": 0.6}),),
        deploys=RELEASES,
        alarm_slo="checkout-latency",
        alarm_at=FAULT_AT + 1200,
    ),
    incident(
        name="ddb-throttle",
        description=(
            "DynamoDB throttles 8% of POST /checkout writes for every tier while concurrency "
            "is 50 or more; retries add 400 ms before the request fails with 503."
        ),
        seed=8080,
        faults=(THROTTLE,),
        deploys=RELEASES,
        alarm_slo="checkout-availability",
    ),
    incident(
        name="ddb-throttle-heavy",
        description=(
            "A surge makes DynamoDB throttle 15% of POST /checkout writes; retries add 600 ms "
            "before the 503, burning checkout availability about 150x."
        ),
        seed=8181,
        faults=(THROTTLE.model_copy(update={"rate": 0.15, "added_ms": 600}),),
        deploys=RELEASES,
        alarm_slo="checkout-availability",
    ),
    incident(
        name="ddb-throttle-hot-keys",
        description=(
            "A few large pro customers create hot partition keys: DynamoDB throttles 40% of "
            "their POST /checkout writes, burning checkout availability about 20x."
        ),
        seed=8282,
        faults=(THROTTLE.model_copy(update={"tier": "pro", "rate": 0.4}),),
        deploys=RELEASES,
        alarm_slo="checkout-availability",
    ),
    noise(
        name="noise",
        description=(
            "A harmless v42 release and a trickle of DynamoDB throttles on 0.3% of checkouts "
            "trip a sensitive alarm, but availability burns only about 3x: no incident."
        ),
        seed=9001,
        faults=(THROTTLE.model_copy(update={"rate": 0.003}),),
        deploys=(*RELEASES, BAD_RELEASE),
        alarm_slo="checkout-availability",
    ),
    noise(
        name="noise-blip",
        description=(
            "Build v42 failed 10% of checkouts for 3 minutes before the pipeline redeployed "
            "v41 on its own; the alarm fires 10 minutes later at about 5x: no incident."
        ),
        seed=9102,
        faults=(Fault(kind="bad_deploy", rate=0.1, build_id="v42", starts_at=FAULT_AT),),
        deploys=(
            *RELEASES,
            BAD_RELEASE,
            Deploy(service="orders", version="v41", build_id="v41", at=FAULT_AT + 180),
        ),
        alarm_slo="checkout-availability",
        alarm_at=FAULT_AT + 600,
    ),
    noise(
        name="noise-catalog-flag",
        description=(
            "Flag slow_catalog adds 450 ms to 30% of GET /catalog requests, a low-traffic "
            "endpoint outside every SLO; checkout latency is healthy: no incident."
        ),
        seed=9203,
        faults=(
            SLOW_INVENTORY.model_copy(
                update={"flag": "slow_catalog", "endpoint": "GET /catalog", "rate": 0.3}
            ),
        ),
        deploys=RELEASES,
        alarm_slo="checkout-latency",
    ),
    incident(
        name="double-fault",
        description=(
            "Build v42 fails 32% of pro checkouts and, 11 minutes later, flag slow_inventory "
            "slows 20% of checkouts. The availability alarm fires on the bad deploy."
        ),
        seed=2222,
        faults=(BAD_DEPLOY, SLOW_INVENTORY.model_copy(update={"starts_at": LATER_AT})),
        deploys=(*RELEASES, BAD_RELEASE),
        alarm_slo="checkout-availability",
    ),
    incident(
        name="double-fault-latency",
        description=(
            "Flag slow_inventory slows 20% of checkouts and, 45 minutes later, build v42 fails "
            "32% of pro checkouts. The latency alarm fires on the flag."
        ),
        seed=2323,
        faults=(SLOW_INVENTORY, BAD_DEPLOY.model_copy(update={"starts_at": LATEST_AT})),
        deploys=(*RELEASES, BAD_RELEASE.model_copy(update={"at": LATEST_AT})),
        alarm_slo="checkout-latency",
    ),
    incident(
        name="double-fault-throttle",
        description=(
            "DynamoDB throttles 8% of checkout writes and, 45 minutes later, flag "
            "slow_inventory slows 20% of checkouts. The availability alarm fires on the throttles."
        ),
        seed=2424,
        faults=(THROTTLE, SLOW_INVENTORY.model_copy(update={"starts_at": LATEST_AT})),
        deploys=RELEASES,
        alarm_slo="checkout-availability",
    ),
)

SCENARIOS: dict[str, Scenario] = {scenario.name: scenario for scenario in CATALOGUE}
