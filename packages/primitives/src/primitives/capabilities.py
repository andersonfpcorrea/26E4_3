from collections.abc import Callable, Iterable
from enum import StrEnum
from inspect import signature
from typing import Any, get_type_hints

from pydantic import BaseModel, Field, model_validator


class Mode(StrEnum):
    """Whether a capability only reads state or changes it."""

    QUERY = "query"
    EFFECT = "effect"


class Reach(StrEnum):
    """Blast radius of an effect: one resource, one service, or everything."""

    SINGLE = "single"
    SERVICE = "service"
    ALL = "all"


class EffectProfile(BaseModel, frozen=True):
    """Risk description of an effect: severity 1..5, reach, reversibility, optional compensator."""

    severity: int = Field(ge=1, le=5)
    reach: Reach
    reversible: bool
    compensator: str | None = None


class Capability(BaseModel, frozen=True, arbitrary_types_allowed=True):
    """A named, typed action an actor may invoke; effects must carry an EffectProfile."""

    name: str
    description: str
    mode: Mode
    input_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]
    effect: EffectProfile | None

    @model_validator(mode="after")
    def _effect_matches_mode(self) -> "Capability":
        if (self.mode is Mode.EFFECT) != (self.effect is not None):
            raise ValueError("effect profile is required if and only if mode is effect")
        return self


def capability[M: BaseModel](
    *,
    name: str,
    description: str,
    mode: Mode,
    effect: EffectProfile | None = None,
) -> Callable[[Callable[[M], Any]], Capability]:
    """Turn a one-parameter handler into a Capability typed by its parameter annotation."""

    def decorate(handler: Callable[[M], Any]) -> Capability:
        parameters = list(signature(handler).parameters)
        if len(parameters) != 1:
            raise TypeError("capability handler must take exactly one parameter")
        input_model = get_type_hints(handler).get(parameters[0])
        if input_model is None:
            raise TypeError(f"capability {name} handler parameter needs a model annotation")
        return Capability(
            name=name,
            description=description,
            mode=mode,
            input_model=input_model,
            handler=handler,
            effect=effect,
        )

    return decorate


class CapabilityRegistry:
    """Lookup of capabilities by name, with narrowing to a per-actor subset.

    Names are unique: registering two capabilities under one name raises ValueError.
    """

    def __init__(self, capabilities: Iterable[Capability]) -> None:
        self._by_name: dict[str, Capability] = {}
        for item in capabilities:
            if item.name in self._by_name:
                raise ValueError(f"duplicate capability name: {item.name}")
            self._by_name[item.name] = item

    def get(self, name: str) -> Capability | None:
        """Return the capability registered under name, or None."""
        return self._by_name.get(name)

    def names(self) -> tuple[str, ...]:
        """Registered capability names in registration order."""
        return tuple(self._by_name)

    def subset(self, names: Iterable[str]) -> "CapabilityRegistry":
        """Registry restricted to names; an unknown name raises KeyError as a declaration bug."""
        return CapabilityRegistry(self._by_name[n] for n in names)
