"""Typed loading of SLO definitions and application configuration from YAML.

Every model forbids unknown keys and out-of-range values, so a misspelled or impossible
setting fails at load time with the file and the key named instead of silently running
with a default.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from yaml import safe_load

Autonomy = Literal["cautious", "balanced", "bold"]
Composition = Literal["single", "flat", "hierarchical"]
Commander = Literal["react", "plan-execute"]
EventsAnalyst = Literal["local", "remote"]

AUTONOMIES: tuple[str, ...] = get_args(Autonomy)
COMPOSITIONS: tuple[str, ...] = get_args(Composition)
COMMANDERS: tuple[str, ...] = get_args(Commander)

MODEL_ROLES: tuple[str, ...] = (
    "commander",
    "metrics-analyst",
    "change-analyst",
    "events-analyst",
    "skeptic",
    "remediator",
    "auditor",
    "reporter",
)
DEFAULT_REMOTE_TIMEOUT = 100.0
DEFAULT_INVESTIGATION_ROUNDS = 2
DEFAULT_MODEL_ID = "amazon.nova-micro-v1:0"


def _default_models() -> dict[str, str]:
    return dict.fromkeys(MODEL_ROLES, DEFAULT_MODEL_ID)


class SloSpec(BaseModel, frozen=True):
    """A service level objective for one endpoint over a fixed window."""

    model_config = ConfigDict(extra="forbid")

    name: str
    service: str
    endpoint: str
    kind: Literal["availability", "latency"]
    target: float = Field(gt=0, lt=1)
    threshold_ms: int | None = Field(default=None, gt=0)
    window_hours: float = Field(gt=0)

    @model_validator(mode="after")
    def _threshold_iff_latency(self) -> Self:
        if (self.kind == "latency") != (self.threshold_ms is not None):
            raise ValueError("threshold_ms is required for latency SLOs and forbidden otherwise")
        return self

    def is_good(self, event: Mapping[str, Any]) -> bool:
        """Tell whether one wide event meets this objective: the single SLI rule.

        Availability counts a request good unless its status is 5xx; latency counts it good
        when it completes within threshold_ms.
        """
        if self.kind == "availability":
            return event["status"] < 500
        return event["duration_ms"] <= (self.threshold_ms or 0)


class SloFile(BaseModel, frozen=True):
    """The SLOs of one window profile with lookup by name; names are unique."""

    model_config = ConfigDict(extra="forbid")

    profile: Literal["production", "demo"]
    slos: tuple[SloSpec, ...]

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        seen: set[str] = set()
        for slo in self.slos:
            if slo.name in seen:
                raise ValueError(f"duplicate SLO name {slo.name}")
            seen.add(slo.name)
        return self

    def get(self, name: str) -> SloSpec:
        """Return the SLO called name, raising KeyError when it is unknown."""
        for slo in self.slos:
            if slo.name == name:
                return slo
        raise KeyError(name)


class AppConfig(BaseModel, frozen=True):
    """Runtime knobs of the incident responder with safe defaults.

    lease_ttl bounds how long one worker may drive a task without renewing its lease, so it
    must exceed the longest single run; stale_after (three lease_ttl when unset) is when a
    task left working is presumed abandoned. scan_limit is how many of the most recently
    written tasks the runtime's ticks and pending-request lookups look at. cooldown_seconds
    is how long after an incident closes a burn alarm of the same SLO still joins it instead
    of opening a new one; the default is the fast-burn long window, one hour. events_analyst
    chooses where the events analyst of the flat and hierarchical compositions runs: `local`
    is the LangGraph actor in this process, `remote` a peer served over A2A; `single` has no
    analysts and ignores it.
    remote_timeout bounds each read of a request to that peer (per read, not in total; see
    RemoteActor) and, when the analyst is remote, must be below watchdog_timeout, so a slow
    peer fails as the analyst's error before the watchdog abandons and retries it.
    investigation_rounds bounds the hierarchical investigation's critique loop: the analysts
    and the skeptic run again, up to that many rounds, until consensus decides a cause the
    skeptic did not challenge.
    """

    model_config = ConfigDict(extra="forbid")

    autonomy: Autonomy = "balanced"
    composition: Composition = "hierarchical"
    commander: Commander = "react"
    events_analyst: EventsAnalyst = "local"
    approver: str = "on-call"
    consensus_weights: dict[str, float] = {}
    watchdog_timeout: float = Field(default=120, gt=0)
    remote_timeout: float = Field(default=DEFAULT_REMOTE_TIMEOUT, gt=0)
    watchdog_attempts: int = Field(default=3, ge=1)
    max_turns: int = Field(default=10, ge=1)
    investigation_rounds: int = Field(default=DEFAULT_INVESTIGATION_ROUNDS, ge=1)
    lease_ttl: float = Field(default=300, gt=0)
    stale_after: float | None = Field(default=None, gt=0)
    scan_limit: int = Field(default=1000, ge=1)
    cooldown_seconds: float = Field(default=3600, ge=0)
    models: dict[str, str] = Field(default_factory=_default_models)

    @model_validator(mode="after")
    def _remote_times_out_before_the_watchdog(self) -> Self:
        if self.events_analyst == "remote" and self.remote_timeout >= self.watchdog_timeout:
            raise ValueError("remote_timeout must be below watchdog_timeout")
        return self

    @field_validator("models")
    @classmethod
    def _models_cover_every_role(cls, models: dict[str, str]) -> dict[str, str]:
        unknown = sorted(set(models) - set(MODEL_ROLES))
        if unknown:
            raise ValueError(f"unknown model role '{unknown[0]}' (known: {', '.join(MODEL_ROLES)})")
        blank = sorted(role for role, model_id in models.items() if not model_id.strip())
        if blank:
            raise ValueError(f"model id for role '{blank[0]}' must not be empty")
        return _default_models() | models


def load_slos(path: Path, profile: str | None = None) -> SloFile:
    """Load SLOs from YAML, filling window_hours from the chosen window profile.

    The profile defaults to the file's own `profile` key, then to production. A file that
    is not a mapping, lacks `windows` or `slos`, or has no window for the profile raises
    ValueError naming the file and what is missing.
    """
    raw = _mapping(path)
    for key in ("windows", "slos"):
        if key not in raw:
            raise ValueError(f"{path} is missing the key '{key}'")
    chosen = profile or raw.get("profile", "production")
    windows = raw["windows"]
    if not isinstance(windows, Mapping) or chosen not in windows:
        known = ", ".join(windows) if isinstance(windows, Mapping) else "none"
        raise ValueError(f"{path} has no window for profile '{chosen}' (known: {known})")
    if not isinstance(raw["slos"], list):
        raise ValueError(f"{path} key 'slos' must be a list")
    window = windows[chosen]
    slos = tuple(SloSpec(window_hours=window, **entry) for entry in raw["slos"])
    return SloFile(profile=chosen, slos=slos)


def load_app_config(path: Path) -> AppConfig:
    """Load AppConfig from YAML, applying defaults for absent keys; an empty file is all defaults.

    A file that is not a mapping raises ValueError naming it.
    """
    return AppConfig(**_mapping(path))


def _mapping(path: Path) -> dict[str, Any]:
    """The YAML file at path as a mapping, empty when the file is; ValueError otherwise."""
    raw = safe_load(path.read_text())
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a mapping of keys to values")
    return raw
