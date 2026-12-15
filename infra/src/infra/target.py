"""The observed world: the orders service on Lambda behind an HTTP API, with its table and flags.

The function is published as a version under the alias `live`, which the API integrates.
Every published version is retained when a deploy replaces it, so the alias can be moved
back to an earlier build (rollback) after later deploys. Moving the alias out of band (from
the console, the CLI or the responder) is drift: the next `cdk deploy` points `live` back at
the version this app synthesizes, so the later version-publishing plan must route alias
shifts through the app (or re-read the live alias) rather than rely on them persisting.

The SLO definitions are baked into the function environment as JSON, so the Lambda
publishes one SLI metric set per SLO without depending on the incident responder package.
"""

from collections.abc import Callable, Sequence
from hashlib import sha256
from json import dumps
from pathlib import Path
from shlex import join
from subprocess import CompletedProcess
from subprocess import run as run_process
from tempfile import TemporaryDirectory
from typing import Any

from aws_cdk import (
    AssetHashType,
    BundlingOptions,
    CfnOutput,
    Duration,
    ILocalBundling,
    RemovalPolicy,
    Stack,
)
from aws_cdk.aws_apigatewayv2 import CfnStage, HttpApi, HttpMethod
from aws_cdk.aws_apigatewayv2_integrations import HttpLambdaIntegration
from aws_cdk.aws_dynamodb import Attribute, AttributeType, BillingMode, Table
from aws_cdk.aws_lambda import Alias, Architecture, Code, Function, Runtime, VersionOptions
from aws_cdk.aws_logs import LogGroup, RetentionDays
from aws_cdk.aws_ssm import StringParameter
from cdk_nag import NagSuppressions
from constructs import Construct
from incident_responder.config import SloSpec
from jsii import implements

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SERVICE_DIR = WORKSPACE_ROOT / "services" / "orders"
LOCK_FILE = WORKSPACE_ROOT / "uv.lock"
HANDLER = "orders.handler.lambda_handler"
DEFAULT_BUILD_ID = "v41"
UV_VERSION = "0.9.5"
FLAGS_PARAMETER_NAME = "/orders/faults"
ROUTES = (
    ("/checkout", HttpMethod.POST),
    ("/orders/{id}", HttpMethod.GET),
    ("/catalog", HttpMethod.GET),
)
ACCESS_LOG_FORMAT = dumps(
    {
        "requestId": "$context.requestId",
        "ip": "$context.identity.sourceIp",
        "requestTime": "$context.requestTime",
        "httpMethod": "$context.httpMethod",
        "routeKey": "$context.routeKey",
        "status": "$context.status",
        "protocol": "$context.protocol",
        "responseLength": "$context.responseLength",
    }
)
ASSET_EXCLUDES = ["tests", "**/__pycache__", "**/*.pyc", ".pytest_cache"]
IGNORED_DIRS = frozenset({"tests", "__pycache__", ".pytest_cache"})


def service_asset_hash(service_dir: Path, lock_file: Path) -> str:
    """Fingerprint a bundled service: the lock bytes plus every source file's path and bytes.

    Tests, caches and bytecode are left out, so the hash changes exactly when the bundle
    could: a source edit, a file added, removed or moved, or a dependency change in the lock.
    """
    digest = sha256(lock_file.read_bytes())
    files = sorted(
        path
        for path in service_dir.rglob("*")
        if path.is_file()
        and path.suffix != ".pyc"
        and not IGNORED_DIRS.intersection(path.relative_to(service_dir).parts)
    )
    for path in files:
        digest.update(b"\0" + path.relative_to(service_dir).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _uv_steps(
    package: str, project: str, requirements: str, output_dir: str, uv: str = "uv"
) -> list[list[str]]:
    """The uv commands that install package from project with its locked dependencies.

    The first exports the dependencies pinned by the workspace lock into requirements; the
    second installs them with the project into output_dir as manylinux aarch64 wheels for
    Python 3.13. Both must run inside the uv workspace.
    """
    return [
        [
            uv,
            "export",
            "--frozen",
            "--package",
            package,
            "--no-dev",
            "--no-emit-workspace",
            "--no-hashes",
            "--quiet",
            "--output-file",
            requirements,
        ],
        [
            uv,
            "pip",
            "install",
            "--quiet",
            "--target",
            output_dir,
            "--python-version",
            "3.13",
            "--python-platform",
            "aarch64-manylinux2014",
            "--only-binary",
            ":all:",
            "--no-binary",
            package,
            "--requirements",
            requirements,
            project,
        ],
    ]


@implements(ILocalBundling)
class UvLocalBundler:
    """Bundle a uv workspace member for Lambda on arm64 Python 3.13 with local uv commands.

    The member's runtime dependencies are exported from the workspace lock (so the bundle
    carries the tested versions) and installed with the member itself into the asset output
    directory as manylinux aarch64 wheels, so no Docker is needed. When uv is missing or a
    command fails, try_bundle returns False and CDK falls back to the Docker bundling command.
    """

    def __init__(
        self, project_dir: Path, run: Callable[..., CompletedProcess] = run_process
    ) -> None:
        """Bundle project_dir, running commands through run (subprocess.run by default)."""
        self._project_dir = project_dir
        self._run = run

    def try_bundle(self, output_dir: str, *args: Any, **kwargs: Any) -> bool:
        """Install the project into output_dir; True on success, False to fall back to Docker."""
        with TemporaryDirectory() as workdir:
            requirements = str(Path(workdir) / "requirements.txt")
            steps = _uv_steps(
                self._project_dir.name, str(self._project_dir), requirements, output_dir
            )
            return all(self._succeeds(command) for command in steps)

    def _succeeds(self, command: list[str]) -> bool:
        """Run command in the project directory and tell whether it exited cleanly."""
        try:
            return self._run(command, cwd=self._project_dir, check=False).returncode == 0
        except OSError:
            return False


def service_bundling(service_dir: Path, workspace_root: Path) -> BundlingOptions:
    """Bundling options for a uv workspace member whose asset source is the workspace root.

    Bundling runs locally with UvLocalBundler. The Docker fallback (arm64 Python 3.13 build
    image) installs a pinned uv and runs the same locked steps against the mounted workspace,
    so both paths ship the dependency versions of the lock.
    """
    uv = "/tmp/uv/bin/uv"
    steps = _uv_steps(
        service_dir.name,
        f"./{service_dir.relative_to(workspace_root).as_posix()}",
        "/tmp/requirements.txt",
        "/asset-output",
        uv=uv,
    )
    script = " && ".join(
        [
            "export HOME=/tmp UV_CACHE_DIR=/tmp/uv-cache",
            f"pip install --quiet --no-cache-dir --target /tmp/uv uv=={UV_VERSION}",
            *(join(step) for step in steps),
        ]
    )
    return BundlingOptions(
        image=Runtime.PYTHON_3_13.bundling_image,
        platform="linux/arm64",
        command=["bash", "-c", script],
        local=UvLocalBundler(service_dir),
    )


def service_code(bundling: bool) -> Code:
    """The function code: the bundled service, or its bare source tree when bundling is off."""
    if not bundling:
        return Code.from_asset(str(SERVICE_DIR / "src"), exclude=ASSET_EXCLUDES)
    return Code.from_asset(
        str(WORKSPACE_ROOT),
        asset_hash_type=AssetHashType.CUSTOM,
        asset_hash=service_asset_hash(SERVICE_DIR, LOCK_FILE),
        bundling=service_bundling(SERVICE_DIR, WORKSPACE_ROOT),
    )


class TargetStack(Stack):
    """The orders service the incident responder watches and remediates.

    Resources: an on-demand DynamoDB table (`pk` string key), the SSM String parameter
    `/orders/faults` holding the fault flags JSON (default `{}`), the Python 3.13 arm64
    function with a one-week log group, its alias `live` on the current (retained) version,
    and an HTTP API routing POST /checkout, GET /orders/{id} and GET /catalog to the alias.
    The function may only GetItem/PutItem on the table and read the parameter. Stateful
    resources are destroyed with the stack, since this is a demo target.

    The build id (env BUILD_ID) is the `build_id` argument, else the `build_id` context
    value, else v41. The known-bad build is produced later by synthesizing with
    `-c build_id=v42`: the changed environment publishes a new version that the alias
    then serves, and the v41 version stays retained for rollback.

    The context flag `bundling=off` packages the service source without its dependencies,
    for synth in tests without network or Docker; otherwise the service is bundled with
    UvLocalBundler, falling back to Docker.
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        slos: Sequence[SloSpec],
        build_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Define the target in scope, baking slos and the build id into the environment."""
        super().__init__(scope, construct_id, **kwargs)
        bundling = self.node.try_get_context("bundling") != "off"
        build = build_id or self.node.try_get_context("build_id") or DEFAULT_BUILD_ID

        self.table = Table(
            self,
            "Orders",
            partition_key=Attribute(name="pk", type=AttributeType.STRING),
            billing_mode=BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )
        self.flags_parameter = StringParameter(
            self, "FaultFlags", parameter_name=FLAGS_PARAMETER_NAME, string_value="{}"
        )
        self.log_group = LogGroup(
            self,
            "OrdersLogs",
            retention=RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        self.function = Function(
            self,
            "OrdersFunction",
            runtime=Runtime.PYTHON_3_13,
            architecture=Architecture.ARM_64,
            handler=HANDLER,
            code=service_code(bundling),
            memory_size=256,
            timeout=Duration.seconds(10),
            log_group=self.log_group,
            current_version_options=VersionOptions(
                removal_policy=RemovalPolicy.RETAIN, description=f"build {build}"
            ),
            environment={
                "TABLE_NAME": self.table.table_name,
                "FLAGS_PARAMETER": self.flags_parameter.parameter_name,
                "BUILD_ID": build,
                "SLOS": dumps([slo.model_dump(mode="json") for slo in slos]),
                "POWERTOOLS_SERVICE_NAME": "orders",
                "POWERTOOLS_METRICS_NAMESPACE": "Orders/SLI",
            },
        )
        self.table.grant(self.function, "dynamodb:GetItem", "dynamodb:PutItem")
        self.flags_parameter.grant_read(self.function)
        self.alias = Alias(self, "Live", alias_name="live", version=self.function.current_version)

        api = HttpApi(self, "OrdersApi")
        access_logs = LogGroup(
            self,
            "ApiAccessLogs",
            retention=RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        stage = api.default_stage.node.default_child
        stage.default_route_settings = CfnStage.RouteSettingsProperty(
            throttling_burst_limit=50, throttling_rate_limit=25
        )
        stage.access_log_settings = CfnStage.AccessLogSettingsProperty(
            destination_arn=access_logs.log_group_arn, format=ACCESS_LOG_FORMAT
        )
        integration = HttpLambdaIntegration("OrdersIntegration", self.alias)
        for path, method in ROUTES:
            api.add_routes(path=path, methods=[method], integration=integration)
        self.api_url = CfnOutput(self, "ApiUrl", value=api.api_endpoint)
        self._suppress_demo_findings(api)

    def _suppress_demo_findings(self, api: HttpApi) -> None:
        """Record the deliberate cdk-nag findings of this demo target, each with a reason."""
        NagSuppressions.add_resource_suppressions(
            self.table,
            [
                {
                    "id": "AwsSolutions-DDB3",
                    "reason": "Point-in-time recovery bills per GB-month for a demo table "
                    "of synthetic orders that is destroyed with the stack and can be regenerated.",
                }
            ],
        )
        NagSuppressions.add_resource_suppressions(
            self.function,
            [
                {
                    "id": "AwsSolutions-L1",
                    "reason": "Python 3.13 is the pinned runtime of the whole project "
                    "(bundled dependencies are locked for it); a newer runtime "
                    "is a deliberate upgrade, not a demo default.",
                }
            ],
        )
        NagSuppressions.add_resource_suppressions(
            self.function.role,
            [
                {
                    "id": "AwsSolutions-IAM4",
                    "reason": "The AWS managed AWSLambdaBasicExecutionRole only writes to "
                    "CloudWatch Logs; the function log group is created by this stack, "
                    "so the managed policy is accepted for the demo.",
                    "applies_to": [
                        "Policy::arn:<AWS::Partition>:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
                    ],
                }
            ],
        )
        NagSuppressions.add_resource_suppressions(
            api,
            [
                {
                    "id": "AwsSolutions-APIG4",
                    "reason": "The orders API is intentionally open: it is a demo target "
                    "driven by an unauthenticated load generator, and callers identify "
                    "themselves only through the x-customer-id and tier headers.",
                }
            ],
            apply_to_children=True,
        )
