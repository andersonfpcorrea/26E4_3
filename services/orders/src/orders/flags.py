"""Runtime fault flags of the orders service, read from a JSON document with a short cache.

A missing, malformed or out-of-range document means no faults: the service keeps serving
with the defaults instead of failing because an operator mistyped an injection.
"""

from collections.abc import Callable

from pydantic import BaseModel, Field, ValidationError

THROTTLE_FREE_BELOW = 50


class Flags(BaseModel, frozen=True):
    """The fault injections in effect and the operator's concurrency cap.

    The defaults are a healthy service. `concurrency_cap` records the reserved concurrency
    an operator set on the function; the injected DynamoDB throttling models a write load
    that a cap below THROTTLE_FREE_BELOW relieves, as in the incident responder's simulation.
    """

    bad_build_error_rate: float = Field(default=0.32, ge=0, le=1)
    added_latency_ms: int = Field(default=0, ge=0)
    slow_inventory: bool = False
    throttle_rate: float = Field(default=0.0, ge=0, le=1)
    concurrency_cap: int | None = Field(default=None, ge=0)

    @property
    def throttling(self) -> bool:
        """Tell whether injected throttling is on: a positive rate and no cap below the limit."""
        return self.throttle_rate > 0 and (
            self.concurrency_cap is None or self.concurrency_cap >= THROTTLE_FREE_BELOW
        )


def parse_flags(raw: str | None) -> Flags:
    """Parse the flags document, falling back to the defaults when it is absent or invalid."""
    try:
        return _strict(raw)
    except ValidationError:
        return Flags()


def _strict(raw: str | None) -> Flags:
    """Parse the flags document: absent means defaults, invalid raises ValidationError."""
    return Flags.model_validate_json(raw) if raw else Flags()


class CachedFlags:
    """The current flags, loaded at most once per ttl seconds.

    A failed load keeps the last flags read, or the defaults before any succeeded, and is
    retried after the next ttl, so an unreachable flag store never fails a request. An
    invalid document means the defaults. Either problem is handed to on_error.
    """

    def __init__(
        self,
        load: Callable[[], str | None],
        clock: Callable[[], float],
        ttl: float = 5.0,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Read the raw document with load, timing the cache with clock."""
        self._load = load
        self._clock = clock
        self._ttl = ttl
        self._on_error = on_error or ignore_error
        self._flags = Flags()
        self._loaded_at: float | None = None

    def current(self) -> Flags:
        """Return the flags, reloading them when the cached copy is ttl seconds old."""
        now = self._clock()
        if self._loaded_at is None or now - self._loaded_at >= self._ttl:
            self._loaded_at = now
            self._refresh()
        return self._flags

    def _refresh(self) -> None:
        """Load and parse the document, reporting a failed load or an invalid document."""
        try:
            raw = self._load()
        except Exception as error:
            self._on_error(error)
            return
        try:
            self._flags = _strict(raw)
        except ValidationError as error:
            self._on_error(error)
            self._flags = Flags()


def ignore_error(error: Exception) -> None:
    """Drop an error report; the default for callers with nothing to report to."""
