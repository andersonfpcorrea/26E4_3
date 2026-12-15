import pytest
from conftest import CONFIG
from incident_responder.config import (
    MODEL_ROLES,
    AppConfig,
    SloFile,
    SloSpec,
    load_app_config,
    load_slos,
)
from incident_responder.offline import scripted_models
from pydantic import ValidationError


def test_demo_profile_uses_short_window():
    slos = load_slos(CONFIG / "slos.yaml", profile="demo")
    assert slos.get("checkout-availability").window_hours == 24


def test_production_is_default_and_latency_has_threshold():
    slos = load_slos(CONFIG / "slos.yaml")
    assert slos.profile == "production"
    assert slos.get("checkout-availability").window_hours == 720
    assert slos.get("checkout-latency").threshold_ms == 300


def test_unknown_slo_raises_key_error():
    with pytest.raises(KeyError):
        load_slos(CONFIG / "slos.yaml").get("nope")


def test_latency_requires_threshold():
    with pytest.raises(ValidationError):
        SloSpec(name="x", service="s", endpoint="e", kind="latency", target=0.99, window_hours=1)


def test_availability_forbids_threshold():
    with pytest.raises(ValidationError):
        SloSpec(
            name="x",
            service="s",
            endpoint="e",
            kind="availability",
            target=0.99,
            threshold_ms=5,
            window_hours=1,
        )


def test_target_must_be_between_zero_and_one():
    with pytest.raises(ValidationError):
        SloSpec(name="x", service="s", endpoint="e", kind="availability", target=1, window_hours=1)


def test_app_config_defaults(tmp_path):
    p = tmp_path / "app.yaml"
    p.write_text("composition: flat\n")
    assert load_app_config(p).composition == "flat" and load_app_config(p).autonomy == "balanced"


def test_app_config_scans_a_thousand_tasks_by_default():
    assert AppConfig().scan_limit == 1000


def test_shipped_app_yaml_loads():
    assert load_app_config(CONFIG / "app.yaml").approver == "on-call"


SLO = {"name": "x", "service": "s", "endpoint": "e", "kind": "availability", "target": 0.99}


@pytest.mark.parametrize(
    "change",
    [{"window_hours": 0}, {"kind": "latency", "threshold_ms": 0, "window_hours": 1}, {"oops": 1}],
)
def test_slo_spec_rejects_bad_values_and_unknown_keys(change):
    with pytest.raises(ValidationError):
        SloSpec(**{**SLO, "window_hours": 1, **change})


def test_slo_file_rejects_duplicate_names():
    spec = SloSpec(**SLO, window_hours=1)
    with pytest.raises(ValidationError, match="duplicate SLO name x"):
        SloFile(profile="production", slos=(spec, spec))


@pytest.mark.parametrize(
    "change",
    [
        {"watchdog_timeout": 0},
        {"watchdog_attempts": 0},
        {"max_turns": 0},
        {"scan_limit": 0},
        {"autonomy": "reckless"},
        {"approvr": "on-call"},
    ],
)
def test_app_config_rejects_bad_values_and_unknown_keys(change):
    with pytest.raises(ValidationError):
        AppConfig(**change)


def test_unknown_profile_is_a_clear_error():
    with pytest.raises(ValueError, match="no window for profile 'staging'"):
        load_slos(CONFIG / "slos.yaml", "staging")


@pytest.mark.parametrize(
    "text,key", [("slos: []\n", "windows"), ("windows: {production: 1}\n", "slos"), ("[]\n", "")]
)
def test_missing_keys_are_a_clear_error(tmp_path, text, key):
    path = tmp_path / "slos.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=f"{path}.*{key}"):
        load_slos(path)


def test_app_config_file_must_be_a_mapping(tmp_path):
    path = tmp_path / "app.yaml"
    path.write_text("- composition\n")
    with pytest.raises(ValueError, match=f"{path} must be a mapping"):
        load_app_config(path)


def test_models_default_every_role_to_nova_micro() -> None:
    assert AppConfig().models == dict.fromkeys(MODEL_ROLES, "amazon.nova-micro-v1:0")


def test_models_can_override_one_role_and_keep_the_rest() -> None:
    config = AppConfig(models={"commander": "amazon.nova-pro-v1:0"})
    assert config.models["commander"] == "amazon.nova-pro-v1:0"
    assert config.models["skeptic"] == "amazon.nova-micro-v1:0"


def test_models_reject_unknown_roles_naming_the_key() -> None:
    with pytest.raises(ValueError, match="plumber"):
        AppConfig(models={"plumber": "amazon.nova-micro-v1:0"})


@pytest.mark.parametrize("blank", ["", "   "])
def test_models_reject_blank_ids_naming_the_role(blank: str) -> None:
    with pytest.raises(ValueError, match="commander"):
        AppConfig(models={"commander": blank})


def test_model_roles_equal_the_roles_the_topologies_request(system_for) -> None:
    requested: set[str] = set()
    for composition in ("single", "flat", "hierarchical"):
        for commander in ("react", "plan-execute"):
            scripted = scripted_models("bad-deploy", composition, commander)

            def recording(role, scripted=scripted):
                requested.add(role)
                return scripted(role)

            system_for("bad-deploy", composition, commander, models=recording)
    assert requested == set(MODEL_ROLES)


def test_lease_and_cooldown_defaults():
    config = AppConfig()
    assert (config.lease_ttl, config.stale_after, config.cooldown_seconds) == (300, None, 3600)


def test_build_system_applies_the_configured_lease_ttl(system_for):
    system, _, _ = system_for("bad-deploy")
    assert system.runtime.lease_ttl == 300
