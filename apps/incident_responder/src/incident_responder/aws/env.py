"""The deployment environment the AWS entry points read, named in one place.

The worker, the HTTP API and the remote events analyst are configured by environment
variables; their names, the app configuration they select and the orders World they locate
live here, so every entry point reads them alike without importing another's wiring.
"""

from collections.abc import Callable, Mapping
from json import loads
from pathlib import Path

from incident_responder.aws.world import aws_world
from incident_responder.config import AppConfig, SloFile, load_app_config
from incident_responder.world import World

LEDGER_TABLE = "LEDGER_TABLE"
LEASES_TABLE = "LEASES_TABLE"
KNOWLEDGE_TABLE = "KNOWLEDGE_TABLE"
CHECKPOINTS_TABLE = "CHECKPOINTS_TABLE"
CHECKPOINT_BUCKET = "CHECKPOINT_BUCKET"
SLOS_PATH = "SLOS_PATH"
SLO_PROFILE = "SLO_PROFILE"
APP_CONFIG_PATH = "APP_CONFIG_PATH"
MODEL_IDS = "MODEL_IDS"
EVENTS_ANALYST = "EVENTS_ANALYST"
ORDERS_LOG_GROUP = "ORDERS_LOG_GROUP"
ORDERS_FUNCTION = "ORDERS_FUNCTION"
ORDERS_ALIAS = "ORDERS_ALIAS"
FLAGS_PARAMETER = "FLAGS_PARAMETER"
TELEGRAM_SECRET_ARN = "TELEGRAM_SECRET_ARN"
EVENTS_ANALYST_URL = "EVENTS_ANALYST_URL"
ANALYST_URL = "ANALYST_URL"
REGION = "AWS_REGION"
DEFAULT_REGION = "us-east-1"


def missing(env: Mapping[str, str], names: tuple[str, ...]) -> None:
    """Raise one ValueError naming every variable of names that env lacks or leaves empty."""
    absent = [name for name in names if not env.get(name)]
    if absent:
        raise ValueError(f"missing environment variables: {', '.join(absent)}")


def app_config(env: Mapping[str, str]) -> AppConfig:
    """The app config from APP_CONFIG_PATH or defaults, with the deployment's overrides.

    MODEL_IDS, a JSON object of role to model id, is laid over the config's models, and
    EVENTS_ANALYST, when set, replaces events_analyst, so a deployment serves the analyst
    remotely while the shared app.yaml keeps the offline default. A malformed value raises
    ValueError.
    """
    path = env.get(APP_CONFIG_PATH)
    config = load_app_config(Path(path)) if path else AppConfig()
    changes: dict[str, object] = {}
    raw = env.get(MODEL_IDS)
    if raw:
        try:
            overrides = loads(raw)
        except ValueError:
            overrides = None
        if not isinstance(overrides, dict):
            raise ValueError(f"{MODEL_IDS} must be a JSON object of role to model id")
        changes["models"] = config.models | overrides
    analyst = env.get(EVENTS_ANALYST)
    if analyst:
        changes["events_analyst"] = analyst
    if not changes:
        return config
    return AppConfig.model_validate(config.model_dump() | changes)


def orders_world(env: Mapping[str, str], slos: SloFile, clock: Callable[[], float]) -> World:
    """The deployed orders service as a World, located by the ORDERS_* and FLAGS_* variables."""
    return aws_world(
        log_group=env[ORDERS_LOG_GROUP],
        function_name=env[ORDERS_FUNCTION],
        alias=env[ORDERS_ALIAS],
        flags_parameter=env[FLAGS_PARAMETER],
        slos=slos,
        clock=clock,
    )
