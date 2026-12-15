import pytest
from primitives.capabilities import (
    Capability,
    CapabilityRegistry,
    EffectProfile,
    Mode,
    Reach,
    capability,
)
from pydantic import BaseModel, ValidationError


class Q(BaseModel):
    service: str


@capability(name="list_deploys", description="List recent deploys", mode=Mode.QUERY)
def list_deploys(args: Q) -> list[str]:
    return [f"{args.service}:v1"]


def test_decorator_builds_query_capability():
    assert list_deploys.input_model is Q
    assert list_deploys.handler(Q(service="orders")) == ["orders:v1"]
    assert list_deploys.effect is None
    assert list_deploys.name == "list_deploys"
    assert list_deploys.mode is Mode.QUERY


def test_effect_requires_profile():
    with pytest.raises(ValidationError):
        Capability(
            name="x",
            description="x",
            mode=Mode.EFFECT,
            input_model=Q,
            handler=lambda a: None,
            effect=None,
        )


def test_severity_bounds():
    with pytest.raises(ValidationError):
        EffectProfile(severity=6, reach=Reach.ALL, reversible=True)
    with pytest.raises(ValidationError):
        EffectProfile(severity=0, reach=Reach.ALL, reversible=True)


def test_registry_subset_unknown_name_fails():
    with pytest.raises(KeyError):
        CapabilityRegistry([list_deploys]).subset(["nope"])


def test_registry_get_names_subset():
    registry = CapabilityRegistry([list_deploys])
    assert registry.get("list_deploys") is list_deploys
    assert registry.get("nope") is None
    assert registry.names() == ("list_deploys",)
    assert registry.subset(["list_deploys"]).names() == ("list_deploys",)


def test_registry_rejects_duplicate_names():
    with pytest.raises(ValueError, match="list_deploys"):
        CapabilityRegistry([list_deploys, list_deploys])


def test_decorator_names_capability_when_annotation_missing():
    with pytest.raises(TypeError, match="untyped"):

        @capability(name="untyped", description="x", mode=Mode.QUERY)
        def untyped(args):
            return None
