from collections.abc import Mapping, Sequence
from os import environ
from pathlib import Path

from aws_cdk import App, Aspects, Environment
from cdk_nag import AwsSolutionsChecks
from incident_responder.config import load_slos

from infra.agent import AgentStack
from infra.load import LoadStack
from infra.slo import SloStack
from infra.target import TargetStack

REGION = "us-east-1"
SLOS_FILE = Path(__file__).resolve().parents[3] / "apps/incident_responder/config/slos.yaml"


def build_app(outdir: str | None = None, context: Mapping[str, str] | None = None) -> App:
    """Assemble the CDK app: the OrdersTarget, OrdersSlo, OrdersLoad and IncidentAgent stacks.

    The environment pins the region and reads the account from CDK_DEFAULT_ACCOUNT when
    present, so synthesis never needs AWS credentials. The SLOs come from the incident
    responder config with the production window profile. Pass outdir to choose where the
    cloud assembly is written and context to set context values such as `bundling=off`;
    IncidentAgent requires `budget_email` (see AgentStack for its other context values).
    Context set by the CDK CLI (`-c key=value`) reaches the app as well.
    """
    app = App(outdir=outdir, context=dict(context or {}))
    env = Environment(region=REGION, account=environ.get("CDK_DEFAULT_ACCOUNT"))
    slos = load_slos(SLOS_FILE, profile="production")
    target = TargetStack(app, "OrdersTarget", slos=slos.slos, env=env)
    SloStack(app, "OrdersSlo", slos=slos, env=env)
    LoadStack(app, "OrdersLoad", target=target, env=env)
    AgentStack(app, "IncidentAgent", target=target, env=env)
    Aspects.of(app).add(AwsSolutionsChecks(verbose=True))
    return app


def context_from_args(argv: Sequence[str]) -> dict[str, str]:
    """The context pairs of CDK-style arguments `-c key=value ...`, values kept as text.

    Lets `infra/app.py` take the same `-c` arguments as the CDK CLI. Anything other than
    `-c` followed by `key=value` raises ValueError.
    """
    context: dict[str, str] = {}
    args = list(argv)
    while args:
        flag = args.pop(0)
        pair = args.pop(0) if flag == "-c" and args else ""
        key, separator, value = pair.partition("=")
        if not key or not separator:
            raise ValueError(f"expected -c key=value, got {flag} {pair}".rstrip())
        context[key] = value
    return context
