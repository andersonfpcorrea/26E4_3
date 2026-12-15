"""A deterministic, in-memory orders service that plays an incident Scenario.

Wide events are a pure function of the scenario, the time and the world state at that time:
each minute, before or after the scenario start, draws its requests from
`Random(f"{seed}:{minute_index}")` (a sign-safe seed, stable across processes), always
consuming the same random numbers per request, so a remediation changes only the
requests it fixes and any window can be regenerated identically.

Releases, flag changes and concurrency caps are timelines. Effects append to them at
`clock()`, so they shape every request from that moment on while the past stays as it was.
An operator change overrides the script: changes scheduled later for the same deploy log,
flag or concurrency cap are dropped. Minutes before the start carry only steady traffic,
since faults begin at or after it, so look-back baselines stay clean.

Metrics are not counted from events: SLO windows span weeks, so `counts` integrates the
expected good and total requests analytically over the stretches where the world state is
constant. Events are generated only for the short windows that queries and verification read.
"""

from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import accumulate, islice, pairwise
from math import ceil, floor, prod
from operator import itemgetter
from random import Random
from typing import Any

from incident_responder.budget import Counts, WindowCounts
from incident_responder.config import SloSpec
from incident_responder.scenarios import FailureMode, Fault, Scenario
from incident_responder.world import Deploy, World

NEVER = float("-inf")
FIRST = itemgetter(0)


def _value_at(changes: list[tuple[float, Any]], t: float) -> Any:
    """Return the value of a timeline of (effective_at, value) changes at time t."""
    return changes[bisect_right(changes, t, key=FIRST) - 1][1]


def _override(changes: list[tuple[float, Any]], at: float, value: Any) -> None:
    """Make value effective from at, dropping every change scheduled after it."""
    changes[:] = [c for c in changes if c[0] <= at]
    changes.append((at, value))


def _pick(modes: Sequence[FailureMode], draw: float) -> FailureMode:
    """Choose a failure mode by weight using one uniform draw in [0, 1)."""
    total = sum(m.weight for m in modes)
    for mode, edge in zip(modes, accumulate(m.weight / total for m in modes), strict=True):
        if draw < edge:
            return mode
    return modes[-1]


class SimulatedWorld:
    """The simulated orders service, implementing every World protocol for one Scenario."""

    def __init__(self, scenario: Scenario, clock: Callable[[], float], start: float) -> None:
        """Play scenario with its time zero at `start`; effects happen at `clock()`."""
        self._scenario = scenario
        self._traffic = scenario.traffic
        self._clock = clock
        self._start = start
        self._deploys: list[Deploy] = sorted(
            (d.model_copy(update={"at": start + d.at}) for d in scenario.deploys),
            key=lambda d: d.at,
        )
        self._rolled_back: dict[str, set[str]] = {}
        service = self._traffic.service
        self._flags: dict[str, dict[str, list[tuple[float, Any]]]] = {
            service: {name: [(NEVER, on)] for name, on in self._traffic.flags.items()}
        }
        for fault in scenario.faults:
            if fault.kind == "latency_flag" and fault.flag is not None:
                self._flags[service][fault.flag] = [(NEVER, False), (start + fault.starts_at, True)]
        self._concurrency: dict[str, list[tuple[float, int]]] = {
            service: [(NEVER, self._traffic.concurrency)]
        }
        self._frozen: dict[str, bool] = {}
        weights = self._traffic.endpoints
        total = sum(weights.values())
        self._endpoints = list(weights)
        self._endpoint_share = {name: w / total for name, w in weights.items()}
        self._endpoint_edges = list(accumulate(w / total for w in weights.values()))
        self._customer_tier = self._partition_customers()
        self._tier_share = {
            tier: n / len(self._customer_tier) for tier, n in Counter(self._customer_tier).items()
        }

    def _partition_customers(self) -> list[str]:
        """Assign each customer of the pool a tier, in the proportions of Traffic.tiers."""
        tiers = self._traffic.tiers
        total = sum(tiers.values())
        size = self._traffic.customers
        bounds = [round(edge * size) for edge in accumulate(w / total for w in tiers.values())]
        names = list(tiers)
        return [names[bisect_right(bounds, i)] for i in range(size)]

    def as_world(self) -> World:
        """Expose this simulation through the World bundle the capabilities depend on."""
        return World(
            events=self, metrics=self, deploys=self, flags=self, controls=self, verifier=self
        )

    def _build_at(self, t: float) -> str | None:
        """Return the build serving the scenario's service at time t."""
        service = self._traffic.service
        serving = None
        for deploy in self._deploys:
            if deploy.at > t:
                break
            if deploy.service == service:
                serving = deploy.build_id
        return serving

    def _active(self, t: float) -> frozenset[int]:
        """Return the indexes of the scenario faults in effect at time t."""
        service = self._traffic.service
        active = set()
        for index, fault in enumerate(self._scenario.faults):
            if t < self._start + fault.starts_at:
                continue
            if fault.kind == "bad_deploy":
                on = self._build_at(t) == fault.build_id
            elif fault.kind == "latency_flag":
                changes = self._flags.get(service, {}).get(fault.flag or "")
                on = bool(changes and _value_at(changes, t))
            else:
                limit = _value_at(self._concurrency[service], t)
                on = limit >= self._traffic.throttle_free_below
            if on:
                active.add(index)
        return frozenset(active)

    def _breakpoints(self) -> list[float]:
        """Return every instant at which the state of the world may change, sorted."""
        points = {d.at for d in self._deploys}
        points.update(self._start + f.starts_at for f in self._scenario.faults)
        for flags in self._flags.values():
            for changes in flags.values():
                points.update(at for at, _ in changes)
        for changes in self._concurrency.values():
            points.update(at for at, _ in changes)
        points.discard(NEVER)
        return sorted(points)

    def events_between(self, start: float, end: float) -> list[dict[str, Any]]:
        """Return the wide events with timestamps in [start, end), oldest first."""
        return list(self._generate(start, end))

    def _generate(self, start: float, end: float) -> Iterator[dict[str, Any]]:
        """Yield the wide events with timestamps in [start, end) lazily, oldest first."""
        if end <= start:
            return
        rpm = self._scenario.requests_per_minute
        spacing = 60 / rpm
        breakpoints = self._breakpoints()
        for minute in range(floor((start - self._start) / 60), ceil((end - self._start) / 60)):
            began = self._start + minute * 60
            lo = bisect_right(breakpoints, began)
            steady = lo == len(breakpoints) or breakpoints[lo] >= began + 60
            state = (self._active(began), self._build_at(began)) if steady else None
            rng = Random(f"{self._scenario.seed}:{minute}")
            for i in range(rpm):
                at = began + i * spacing
                draws = self._draw(rng)
                if not start <= at < end:
                    continue
                active, build = (self._active(at), self._build_at(at)) if state is None else state
                yield self._event(draws, active, build)

    def _draw(self, rng: Random) -> tuple[Any, ...]:
        """Consume the fixed set of random numbers one request needs, whatever the state."""
        t = self._traffic
        endpoint = rng.random()
        customer = rng.randrange(t.customers)
        if rng.random() < t.tail_rate:
            base = rng.uniform(t.tail_low_ms, t.tail_high_ms)
        else:
            base = rng.triangular(t.latency_low_ms, t.latency_high_ms, t.latency_mode_ms)
        cold = rng.random() < t.cold_start_rate
        server = rng.random()
        client = rng.random()
        mode = rng.random()
        ddb = rng.uniform(t.ddb_low_ms, t.ddb_high_ms)
        request = rng.getrandbits(48)
        hits = tuple(rng.random() for _ in self._scenario.faults)
        return endpoint, customer, base, cold, server, client, mode, ddb, request, hits

    def _event(
        self, draws: tuple[Any, ...], active: frozenset[int], build: str | None
    ) -> dict[str, Any]:
        """Shape one wide event from its random draws and the world state at its time."""
        t = self._traffic
        endpoint_draw, customer, base, cold, server, client, mode, ddb, request, hits = draws
        endpoint = self._endpoints[
            min(bisect_right(self._endpoint_edges, endpoint_draw), len(self._endpoints) - 1)
        ]
        tier = self._customer_tier[customer]
        added = t.cold_start_ms if cold else 0
        failure: FailureMode | None = None
        throttled = False
        flags: list[str] = []
        for index, (fault, hit) in enumerate(zip(self._scenario.faults, hits, strict=True)):
            if not self._applies(fault, index, active, endpoint, tier):
                continue
            if fault.flag is not None:
                flags.append(fault.flag)
            if hit >= fault.rate:
                continue
            added += fault.added_ms
            if fault.kind == "throttle":
                throttled = True
                ddb += fault.added_ms
            if fault.kind in t.failures:
                failure = _pick(t.failures[fault.kind], mode)
        if failure is None and server < t.server_error_rate:
            failure = t.server_error
        if failure is None and client < t.client_error_rate:
            failure = t.client_error
        return {
            "request_id": f"{request:012x}",
            "endpoint": endpoint,
            "method": endpoint.split(" ", 1)[0],
            "status": failure.status if failure else 200,
            "duration_ms": int(base) + added,
            "customer_id": f"cus_{customer:05d}",
            "customer_tier": tier,
            "build_id": build,
            "function_version": t.function_version,
            "cold_start": cold,
            "ddb_latency_ms": int(ddb),
            "ddb_outcome": "throttled" if throttled else "ok",
            "fault_flags": ",".join(sorted(flags)),
            "error_type": failure.error_type if failure else None,
        }

    @staticmethod
    def _applies(
        fault: Fault, index: int, active: frozenset[int], endpoint: str, tier: str
    ) -> bool:
        """Tell whether an active fault targets requests of this endpoint and tier."""
        return (
            index in active
            and fault.endpoint == endpoint
            and (fault.tier is None or fault.tier == tier)
        )

    def query(
        self,
        *,
        start: float,
        end: float,
        filters: Mapping[str, str] | None = None,
        group_by: Sequence[str] = (),
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return matching events in [start, end), or per-group counts, largest first.

        A filter matches when the event field, rendered with str, equals its value, so an
        unknown field matches nothing.
        """
        wanted = dict(filters or {})
        matching = (
            e
            for e in self._generate(start, end)
            if all(str(e.get(k)) == v for k, v in wanted.items())
        )
        if not group_by:
            return list(islice(matching, max(0, limit)))
        groups = Counter(tuple(e.get(g) for g in group_by) for e in matching)
        return [
            {**dict(zip(group_by, key, strict=True)), "count": n}
            for key, n in groups.most_common(limit)
        ]

    def counts(self, spec: SloSpec, now: float) -> WindowCounts:
        """Return the expected SLI counts of spec over every window ending at now."""
        return WindowCounts(
            window=self._expected(spec, now - spec.window_hours * 3600, now),
            h1=self._expected(spec, now - 3600, now),
            m5=self._expected(spec, now - 300, now),
            h6=self._expected(spec, now - 6 * 3600, now),
            m30=self._expected(spec, now - 1800, now),
        )

    def _expected(self, spec: SloSpec, start: float, end: float) -> Counts:
        """Integrate expected good and total requests of spec over [start, end).

        The window is cut at every state change; within a stretch the active faults are
        fixed, so its requests are its length times the rate of spec's endpoint, and its
        good share follows from the traffic distributions and the fault rates.
        """
        rate = self._scenario.requests_per_minute / 60 * self._endpoint_share.get(spec.endpoint, 0)
        edges = [start, *(p for p in self._breakpoints() if start < p < end), end]
        total = good = 0.0
        for left, right in pairwise(edges):
            n = (right - left) * rate
            total += n
            good += n * self._good_share(spec, self._active(left))
        bad = round(total - good)
        return Counts(good=round(total) - bad, total=round(total))

    def _good_share(self, spec: SloSpec, active: frozenset[int]) -> float:
        """Return the probability that a request to spec's endpoint meets spec."""
        t = self._traffic
        share = 0.0
        for tier, weight in self._tier_share.items():
            hitting = [
                f
                for i, f in enumerate(self._scenario.faults)
                if self._applies(f, i, active, spec.endpoint, tier)
            ]
            if spec.kind == "availability":
                failing = [f.rate for f in hitting if f.kind in t.failures]
                share += weight * (1 - t.server_error_rate) * prod(1 - r for r in failing)
                continue
            delays: dict[int, float] = {0: 1.0}
            adders = [(t.cold_start_rate, t.cold_start_ms)]
            adders += [(f.rate, f.added_ms) for f in hitting if f.added_ms]
            for p, ms in adders:
                spread: dict[int, float] = {}
                for delay, q in delays.items():
                    spread[delay] = spread.get(delay, 0.0) + q * (1 - p)
                    spread[delay + ms] = spread.get(delay + ms, 0.0) + q * p
                delays = spread
            threshold = spec.threshold_ms or 0
            share += weight * sum(
                q * self._base_latency_cdf(threshold + 1 - delay) for delay, q in delays.items()
            )
        return share

    def _base_latency_cdf(self, x: float) -> float:
        """Return P(base latency < x) for the triangular body mixed with the uniform tail."""
        t = self._traffic
        a, b, c = t.latency_low_ms, t.latency_high_ms, t.latency_mode_ms
        if x <= a:
            body = 0.0
        elif x <= c:
            body = (x - a) ** 2 / ((b - a) * (c - a))
        elif x < b:
            body = 1 - (b - x) ** 2 / ((b - a) * (b - c))
        else:
            body = 1.0
        lo, hi = t.tail_low_ms, t.tail_high_ms
        tail = min(1.0, max(0.0, (x - lo) / (hi - lo)))
        return (1 - t.tail_rate) * body + t.tail_rate * tail

    def verify(self, spec: SloSpec, since: float, minutes: int = 5) -> Counts:
        """Count spec's good and total requests in [since, since + minutes) from real events.

        The simulation looks ahead instead of waiting; a deployed system waits the minutes.
        """
        events = [
            e for e in self._generate(since, since + minutes * 60) if e["endpoint"] == spec.endpoint
        ]
        return Counts(good=sum(spec.is_good(e) for e in events), total=len(events))

    def _visible(self, service: str) -> list[Deploy]:
        """Return the deploys of service that happened by now, oldest first."""
        now = self._clock()
        return [d for d in self._deploys if d.service == service and d.at <= now]

    def history(self, service: str, limit: int = 10) -> list[Deploy]:
        """Return the latest deploys of service, newest first."""
        return self._visible(service)[::-1][:limit]

    def current(self, service: str) -> Deploy:
        """Return the deploy of service serving now, raising LookupError for unknown ones."""
        visible = self._visible(service)
        if not visible:
            raise LookupError(f"no deploys of {service}")
        return visible[-1]

    def rollback(self, service: str) -> Deploy:
        """Redeploy the latest earlier build never rolled back from, effective now.

        Repeated rollbacks walk further back instead of returning to a bad build; with
        nothing earlier to return to the current deploy stays and is returned. Deploys of
        service scheduled after now are cancelled.
        """
        serving = self.current(service)
        abandoned = self._rolled_back.setdefault(service, set())
        candidates = [
            d
            for d in reversed(self._visible(service))
            if d.build_id not in abandoned and d.build_id != serving.build_id
        ]
        if not candidates:
            return serving
        abandoned.add(serving.build_id)
        target = candidates[0]
        now = self._clock()
        restored = target.model_copy(update={"at": now})
        self._deploys = [d for d in self._deploys if d.service != service or d.at <= now]
        self._deploys.append(restored)
        self._deploys.sort(key=lambda d: d.at)
        return restored

    def get(self, service: str) -> dict[str, Any]:
        """Return every flag of service with its value now."""
        now = self._clock()
        return {name: _value_at(c, now) for name, c in self._flags.get(service, {}).items()}

    def set(self, service: str, flag: str, value: Any) -> None:
        """Change a flag of service from now on, cancelling its scheduled changes."""
        changes = self._flags.setdefault(service, {}).setdefault(flag, [(NEVER, None)])
        _override(changes, self._clock(), value)

    def set_concurrency(self, service: str, value: int) -> None:
        """Cap the concurrency of service from now on; low caps stop DynamoDB throttling.

        Scheduled cap changes after now are cancelled.
        """
        changes = self._concurrency.setdefault(service, [(NEVER, self._traffic.concurrency)])
        _override(changes, self._clock(), value)

    def freeze(self, service: str, on: bool) -> None:
        """Record whether new deploys of service are blocked."""
        self._frozen[service] = on

    def frozen(self, service: str) -> bool:
        """Tell whether deploys of service are frozen."""
        return self._frozen.get(service, False)
