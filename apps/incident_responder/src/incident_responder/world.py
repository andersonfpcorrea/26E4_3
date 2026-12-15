"""The ports through which the incident responder observes and changes the service it guards.

Every adapter, simulated or real, implements these protocols; capabilities only ever see a
World, so investigations and remediations run unchanged against any of them.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from incident_responder.budget import Counts, WindowCounts
from incident_responder.config import SloSpec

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


class Deploy(BaseModel, frozen=True):
    """One release of a service's code, effective from `at` until the next deploy."""

    service: str
    version: str
    build_id: str
    at: float


@runtime_checkable
class EventStore(Protocol):
    """Wide events of the service, one per request, queryable by time, filters and groups."""

    def query(
        self,
        *,
        start: float,
        end: float,
        filters: Mapping[str, str] | None = None,
        group_by: Sequence[str] = (),
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return raw events in [start, end), or one row per group with a `count` key."""
        ...


@runtime_checkable
class MetricsSource(Protocol):
    """Pre-aggregated SLI counts over the SLO window and the burn-rate alerting windows."""

    def counts(self, spec: SloSpec, now: float) -> WindowCounts:
        """Return good and total events of spec for every window ending at now."""
        ...


@runtime_checkable
class DeployLog(Protocol):
    """The release history of each service and the rollback lever."""

    def history(self, service: str, limit: int = 10) -> list[Deploy]:
        """Return the latest deploys, newest first."""
        ...

    def current(self, service: str) -> Deploy:
        """Return the deploy serving traffic now."""
        ...

    def rollback(self, service: str) -> Deploy:
        """Make the previous good deploy current again and return it."""
        ...


@runtime_checkable
class FlagStore(Protocol):
    """Feature flags of each service."""

    def get(self, service: str) -> dict[str, Any]:
        """Return the current value of every flag of service."""
        ...

    def set(self, service: str, flag: str, value: Any) -> None:
        """Change one flag from now on."""
        ...


@runtime_checkable
class Controls(Protocol):
    """Operational levers of each service besides deploys and flags."""

    def set_concurrency(self, service: str, value: int) -> None:
        """Cap the service's concurrent executions from now on."""
        ...

    def freeze(self, service: str, on: bool) -> None:
        """Block or allow new deploys of service."""
        ...


@runtime_checkable
class Verifier(Protocol):
    """Counts an SLO's requests right after a remediation, to tell whether it worked."""

    def verify(self, spec: SloSpec, since: float, minutes: int = 5) -> Counts:
        """Return good and total requests of spec in [since, since + minutes)."""
        ...


class World(BaseModel, arbitrary_types_allowed=True, frozen=True):
    """Everything the responder can see and touch, bundled as one dependency.

    The verifier is optional: without one, verification reads the metrics source instead.
    """

    events: EventStore
    metrics: MetricsSource
    deploys: DeployLog
    flags: FlagStore
    controls: Controls
    verifier: Verifier | None = None
