"""The orders service as a pure function of a request, its ports and the fault flags.

Every request yields a response and one wide event with exactly the dimensions the incident
responder queries. Faults reproduce the simulated world of the responder: build v42 throws
on a share of pro checkouts (500 TypeError or 502 Runtime.ExitError, 60/40), slow_inventory
adds 450 ms to a fifth of checkouts, and DynamoDB throttling retries for 400 ms before
failing with 503 unless the operator capped concurrency below 50, so the real service and
the simulation tell the same story.

The SLI rule and the dimensions mirror the incident responder's SloSpec.is_good and DIMENSIONS
without importing them, so the deployed bundle carries no responder dependencies; the tests
hold each pair equal.
"""

from collections.abc import Callable, Mapping, Sequence
from json import dumps
from random import Random
from secrets import token_hex
from typing import Any, Literal, NamedTuple, Protocol, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from orders.flags import Flags, ignore_error

DIMENSIONS: tuple[str, ...] = (
    "request_id",
    "endpoint",
    "method",
    "status",
    "duration_ms",
    "customer_id",
    "customer_tier",
    "build_id",
    "function_version",
    "cold_start",
    "ddb_latency_ms",
    "ddb_outcome",
    "fault_flags",
    "error_type",
)

CHECKOUT = "POST /checkout"
GET_ORDER = "GET /orders/{id}"
CATALOG = "GET /catalog"
UNMATCHED = "unmatched"

BAD_BUILD = "v42"
BAD_BUILD_TIER = "pro"
BAD_BUILD_FAILURES: tuple[tuple[int, str, float], ...] = (
    (500, "TypeError", 0.6),
    (502, "Runtime.ExitError", 0.4),
)
SLOW_INVENTORY_MS = 450
SLOW_INVENTORY_RATE = 0.2
THROTTLE_RETRY_MS = 400
THROTTLED_ERROR = "ProvisionedThroughputExceededException"

TIERS = frozenset({"free", "team", "pro"})
OTHER_TIER = "other"
MAX_CUSTOMER_ID = 64
MAX_ITEMS = 50
MAX_BODY_BYTES = 16 * 1024

CATALOG_ITEMS: tuple[dict[str, Any], ...] = (
    {"sku": "sku-1", "name": "Espresso beans 1 kg", "price_cents": 2490},
    {"sku": "sku-2", "name": "Pour-over kettle", "price_cents": 5900},
    {"sku": "sku-3", "name": "Ceramic dripper", "price_cents": 3200},
)


class Request(BaseModel, frozen=True):
    """One HTTP request to the service, already stripped of its transport.

    The tier is lower-cased and mapped onto the known tiers, anything else becoming
    "other", and the customer id is cut to 64 characters, so caller-supplied identity can
    neither invent tiers nor blow up the cardinality or size of the wide events.
    """

    method: str
    path: str
    customer_id: str
    customer_tier: str
    body: dict = {}

    @field_validator("customer_tier")
    @classmethod
    def _known_tier(cls, value: str) -> str:
        tier = value.strip().lower()
        return tier if tier in TIERS else OTHER_TIER

    @field_validator("customer_id")
    @classmethod
    def _bounded_id(cls, value: str) -> str:
        return value[:MAX_CUSTOMER_ID]


class Store(Protocol):
    """Durable storage of orders keyed by order id."""

    def put_order(self, order: dict) -> None:
        """Persist order, raising StoreThrottled when the store sheds the write."""
        ...

    def get_order(self, order_id: str) -> dict | None:
        """Return the order with order_id, or None when there is none."""
        ...


class StoreThrottled(Exception):
    """The store rejected a call for exceeding its throughput."""


class Objective(Protocol):
    """Anything that judges a wide event of one endpoint against a service level objective."""

    @property
    def name(self) -> str:
        """The objective's unique name."""
        ...

    @property
    def endpoint(self) -> str:
        """The endpoint whose events the objective judges."""
        ...

    def is_good(self, event: Mapping[str, Any]) -> bool:
        """Tell whether the event meets the objective."""
        ...


class SliRule(BaseModel, frozen=True):
    """The service's copy of an SLO's good-event rule, built from the SLO definition.

    Unknown keys are ignored, so a full SLO definition serialised by the infrastructure
    loads as is.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    endpoint: str
    kind: Literal["availability", "latency"]
    threshold_ms: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _threshold_iff_latency(self) -> Self:
        if (self.kind == "latency") != (self.threshold_ms is not None):
            raise ValueError("threshold_ms is required for latency SLOs and forbidden otherwise")
        return self

    def is_good(self, event: Mapping[str, Any]) -> bool:
        """Availability is good unless the status is 5xx; latency is good within threshold_ms."""
        if self.kind == "availability":
            return event["status"] < 500
        return event["duration_ms"] <= (self.threshold_ms or 0)


_RULES = TypeAdapter(tuple[SliRule, ...])


def load_rules(raw: str | None) -> tuple[SliRule, ...]:
    """Parse a JSON list of SLO definitions into rules; absent or invalid input is a ValueError."""
    if not raw:
        raise ValueError("SLO definitions are required (JSON list of SLOs)")
    try:
        return _RULES.validate_json(raw)
    except ValidationError as error:
        raise ValueError(f"invalid SLO definitions: {error}") from error


def sli(event: Mapping[str, Any], slos: Sequence[Objective]) -> dict[str, tuple[int, int]]:
    """Return (good, total) of this one event for every SLO of the event's endpoint."""
    return {
        slo.name: (int(slo.is_good(event)), 1) for slo in slos if slo.endpoint == event["endpoint"]
    }


class _Result(NamedTuple):
    """What an endpoint produced, before it is shaped into a response and an event."""

    status: int
    body: dict
    error_type: str | None = None
    ddb_latency_ms: int = 0
    ddb_outcome: str = "ok"
    fault_flags: tuple[str, ...] = ()


class _StoreCall(NamedTuple):
    """The outcome of one store call: its value, how it ended, its latency and any error."""

    value: Any
    outcome: str
    latency_ms: int
    error_type: str | None


def route(method: str, path: str) -> tuple[str, dict[str, str]]:
    """Match a request to its endpoint template and path parameters; unknown is UNMATCHED."""
    parts = [p for p in path.split("/") if p]
    if method == "POST" and parts == ["checkout"]:
        return CHECKOUT, {}
    if method == "GET" and parts == ["catalog"]:
        return CATALOG, {}
    if method == "GET" and len(parts) == 2 and parts[0] == "orders":
        return GET_ORDER, {"id": parts[1]}
    return UNMATCHED, {}


def handle(
    request: Request,
    *,
    store: Store,
    flags: Flags,
    build_id: str,
    function_version: str,
    rng: Random,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    request_id: str | None = None,
    cold_start: bool = False,
    on_store_error: Callable[[Exception], None] | None = None,
) -> tuple[int, dict, dict]:
    """Serve request and return (status, body, wide event).

    The request id defaults to a random one; latency is measured with clock, and injected
    delays happen through sleep, so a fake clock makes the whole request deterministic.
    Order ids come from the operating system's CSPRNG, never from rng. An unexpected store
    error becomes a 500 in the event and is handed to on_store_error with its traceback.
    """
    report = on_store_error or ignore_error
    started = clock()
    generated = f"{rng.getrandbits(48):012x}"
    endpoint, params = route(request.method, request.path)
    if endpoint == CHECKOUT:
        result = _checkout(request, store, flags, build_id, rng, clock, sleep, report)
    elif endpoint == GET_ORDER:
        result = _get_order(params["id"], request.customer_id, store, clock, report)
    elif endpoint == CATALOG:
        result = _Result(200, {"items": list(CATALOG_ITEMS)})
    else:
        result = _Result(404, {"error": "route not found"}, error_type="RouteNotFound")
    event = {
        "request_id": request_id or generated,
        "endpoint": endpoint,
        "method": request.method,
        "status": result.status,
        "duration_ms": round((clock() - started) * 1000),
        "customer_id": request.customer_id,
        "customer_tier": request.customer_tier,
        "build_id": build_id,
        "function_version": function_version,
        "cold_start": cold_start,
        "ddb_latency_ms": result.ddb_latency_ms,
        "ddb_outcome": result.ddb_outcome,
        "fault_flags": ",".join(sorted(result.fault_flags)),
        "error_type": result.error_type,
    }
    return result.status, result.body, event


def _checkout(
    request: Request,
    store: Store,
    flags: Flags,
    build_id: str,
    rng: Random,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    report: Callable[[Exception], None],
) -> _Result:
    """Place an order, suffering whichever injected faults hit this request."""
    slow, fail, mode, throttle = rng.random(), rng.random(), rng.random(), rng.random()
    fault_flags = ("slow_inventory",) if flags.slow_inventory else ()
    delay = flags.added_latency_ms
    if flags.slow_inventory and slow < SLOW_INVENTORY_RATE:
        delay += SLOW_INVENTORY_MS
    if delay:
        sleep(delay / 1000)
    if (
        build_id == BAD_BUILD
        and request.customer_tier == BAD_BUILD_TIER
        and fail < flags.bad_build_error_rate
    ):
        status, error_type = _pick(BAD_BUILD_FAILURES, mode)
        return _Result(status, {"error": error_type}, error_type, fault_flags=fault_flags)
    problem = _invalid_checkout(request.body)
    if problem:
        return _Result(400, {"error": problem}, "ValidationError", fault_flags=fault_flags)
    order_id = f"ord_{token_hex(16)}"
    order = {
        "order_id": order_id,
        "customer_id": request.customer_id,
        "items": request.body["items"],
        "created_at": int(clock()),
    }

    def write() -> None:
        if flags.throttling and throttle < flags.throttle_rate:
            sleep(THROTTLE_RETRY_MS / 1000)
            raise StoreThrottled(THROTTLED_ERROR)
        store.put_order(order)

    call = _call_store(write, clock, report)
    if call.outcome == "ok":
        return _Result(200, {"order_id": order_id}, None, call.latency_ms, "ok", fault_flags)
    status = 503 if call.outcome == "throttled" else 500
    return _Result(
        status,
        {"error": call.error_type},
        call.error_type,
        call.latency_ms,
        call.outcome,
        fault_flags,
    )


def _invalid_checkout(body: Mapping[str, Any]) -> str | None:
    """Explain what is wrong with a checkout body, or return None when it is acceptable.

    The body must serialise to at most 16 KB with finite numbers only, and `items` must be
    a list of 1 to 50 objects or strings.
    """
    try:
        size = len(dumps(body, allow_nan=False).encode())
    except (TypeError, ValueError):
        return "body must be JSON with finite numbers"
    if size > MAX_BODY_BYTES:
        return f"body must be at most {MAX_BODY_BYTES} bytes"
    items = body.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        return f"items must be a list of 1 to {MAX_ITEMS} entries"
    if not all(isinstance(item, dict | str) for item in items):
        return "each item must be an object or a string"
    return None


def _get_order(
    order_id: str,
    customer_id: str,
    store: Store,
    clock: Callable[[], float],
    report: Callable[[Exception], None],
) -> _Result:
    """Read one order back; another customer's order is indistinguishable from a missing one."""
    call = _call_store(lambda: store.get_order(order_id), clock, report)
    if call.outcome != "ok":
        status = 503 if call.outcome == "throttled" else 500
        return _Result(
            status, {"error": call.error_type}, call.error_type, call.latency_ms, call.outcome
        )
    if call.value is None or call.value.get("customer_id") != customer_id:
        return _Result(404, {"error": "order not found"}, "OrderNotFound", call.latency_ms, "ok")
    return _Result(200, call.value, None, call.latency_ms, "ok")


def _call_store(
    call: Callable[[], Any], clock: Callable[[], float], report: Callable[[Exception], None]
) -> _StoreCall:
    """Time a store call and classify how it ended: ok, throttled or error (reported)."""
    started = clock()
    try:
        value = call()
    except StoreThrottled:
        return _StoreCall(None, "throttled", _elapsed_ms(started, clock), THROTTLED_ERROR)
    except Exception as error:
        report(error)
        return _StoreCall(None, "error", _elapsed_ms(started, clock), type(error).__name__)
    return _StoreCall(value, "ok", _elapsed_ms(started, clock), None)


def _elapsed_ms(started: float, clock: Callable[[], float]) -> int:
    """Milliseconds since started, by clock."""
    return round((clock() - started) * 1000)


def _pick(modes: Sequence[tuple[int, str, float]], draw: float) -> tuple[int, str]:
    """Choose a (status, error_type) failure mode by weight with one uniform draw in [0, 1)."""
    total = sum(weight for _, _, weight in modes)
    edge = 0.0
    for status, error_type, weight in modes:
        edge += weight / total
        if draw < edge:
            return status, error_type
    return modes[-1][0], modes[-1][1]
