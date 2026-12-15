from json import loads
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from aws_cdk import App, DockerImage, Environment
from aws_cdk.assertions import Match, Template
from incident_responder.config import load_slos
from infra.target import (
    SERVICE_DIR,
    WORKSPACE_ROOT,
    TargetStack,
    UvLocalBundler,
    service_asset_hash,
    service_bundling,
)

from infra.app import SLOS_FILE

SLOS = load_slos(SLOS_FILE, profile="production").slos


@pytest.fixture(scope="module")
def stack() -> TargetStack:
    app = App(context={"bundling": "off"})
    return TargetStack(app, "OrdersTarget", slos=SLOS, env=Environment(region="us-east-1"))


@pytest.fixture(scope="module")
def template(stack: TargetStack) -> Template:
    return Template.from_stack(stack)


def _function(template: Template) -> dict:
    functions = template.find_resources("AWS::Lambda::Function")
    assert len(functions) == 1
    return next(iter(functions.values()))["Properties"]


def test_table_is_on_demand_with_string_pk_and_destroyed(template: Template) -> None:
    template.resource_count_is("AWS::DynamoDB::Table", 1)
    template.has_resource(
        "AWS::DynamoDB::Table",
        {
            "Properties": {
                "BillingMode": "PAY_PER_REQUEST",
                "KeySchema": [{"AttributeName": "pk", "KeyType": "HASH"}],
                "AttributeDefinitions": [{"AttributeName": "pk", "AttributeType": "S"}],
            },
            "DeletionPolicy": "Delete",
            "UpdateReplacePolicy": "Delete",
        },
    )


def test_function_runs_python_313_on_arm64(template: Template) -> None:
    props = _function(template)
    assert props["Runtime"] == "python3.13"
    assert props["Architectures"] == ["arm64"]
    assert props["Handler"] == "orders.handler.lambda_handler"


def test_function_environment(template: Template, stack: TargetStack) -> None:
    env = _function(template)["Environment"]["Variables"]
    assert env["BUILD_ID"] == "v41"
    assert env["POWERTOOLS_SERVICE_NAME"] == "orders"
    assert env["POWERTOOLS_METRICS_NAMESPACE"] == "Orders/SLI"
    assert env["TABLE_NAME"] == {"Ref": stack.resolve(stack.table.node.default_child.logical_id)}
    assert env["FLAGS_PARAMETER"] == {
        "Ref": stack.resolve(stack.flags_parameter.node.default_child.logical_id)
    }


def test_function_environment_carries_the_production_slos(template: Template) -> None:
    env = _function(template)["Environment"]["Variables"]
    assert loads(env["SLOS"]) == [slo.model_dump(mode="json") for slo in SLOS]


def test_published_versions_survive_deploys_for_rollback(template: Template) -> None:
    template.has_resource(
        "AWS::Lambda::Version", {"DeletionPolicy": "Retain", "UpdateReplacePolicy": "Retain"}
    )


def test_version_description_names_the_build(template: Template) -> None:
    template.has_resource_properties("AWS::Lambda::Version", {"Description": "build v41"})


def test_build_id_defaults_to_v41_and_comes_from_parameter_or_context() -> None:
    def build_id(context: dict, **kwargs: str) -> str:
        app = App(context={"bundling": "off", **context})
        stack = TargetStack(app, "OrdersTarget", slos=SLOS, **kwargs)
        return _function(Template.from_stack(stack))["Environment"]["Variables"]["BUILD_ID"]

    assert build_id({}) == "v41"
    assert build_id({"build_id": "v42"}) == "v42"
    assert build_id({"build_id": "v42"}, build_id="v43") == "v43"


def test_alias_live_points_at_a_published_version(template: Template) -> None:
    template.resource_count_is("AWS::Lambda::Version", 1)
    template.has_resource_properties(
        "AWS::Lambda::Alias",
        {"Name": "live", "FunctionVersion": Match.object_like({"Fn::GetAtt": Match.any_value()})},
    )


def test_http_api_routes_integrate_the_alias(template: Template, stack: TargetStack) -> None:
    template.resource_count_is("AWS::ApiGatewayV2::Api", 1)
    routes = {
        r["Properties"]["RouteKey"]
        for r in template.find_resources("AWS::ApiGatewayV2::Route").values()
    }
    assert routes == {"POST /checkout", "GET /orders/{id}", "GET /catalog"}
    alias_id = stack.resolve(stack.alias.node.default_child.logical_id)
    integrations = template.find_resources("AWS::ApiGatewayV2::Integration")
    assert integrations
    for integration in integrations.values():
        assert integration["Properties"]["IntegrationUri"] == {"Ref": alias_id}
        assert integration["Properties"]["PayloadFormatVersion"] == "2.0"


def test_api_url_output(template: Template) -> None:
    assert "ApiUrl" in template.find_outputs("ApiUrl")


def test_fault_flags_parameter_defaults_to_empty_json(template: Template) -> None:
    template.has_resource_properties(
        "AWS::SSM::Parameter", {"Name": "/orders/faults", "Type": "String", "Value": "{}"}
    )


def test_log_group_keeps_a_week_and_is_destroyed(template: Template, stack: TargetStack) -> None:
    template.has_resource(
        "AWS::Logs::LogGroup",
        {"Properties": {"RetentionInDays": 7}, "DeletionPolicy": "Delete"},
    )
    groups = template.find_resources("AWS::Logs::LogGroup")
    assert _function(template)["LoggingConfig"]["LogGroup"] == {"Ref": next(iter(groups))}


def _statements(template: Template) -> list[dict]:
    return [
        statement
        for policy in template.find_resources("AWS::IAM::Policy").values()
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]
    ]


def _listed(value: object) -> list:
    return value if isinstance(value, list) else [value]


def test_function_may_only_get_and_put_items(template: Template) -> None:
    actions = {
        a
        for s in _statements(template)
        for a in _listed(s["Action"])
        if str(a).startswith("dynamodb:")
    }
    assert actions == {"dynamodb:GetItem", "dynamodb:PutItem"}


def test_dynamodb_grants_never_target_every_resource(template: Template) -> None:
    dynamo = [
        s
        for s in _statements(template)
        if any(str(a).startswith("dynamodb:") for a in _listed(s["Action"]))
    ]
    assert dynamo
    for statement in dynamo:
        assert "*" not in _listed(statement["Resource"])
        assert "dynamodb:*" not in _listed(statement["Action"])


def test_function_reads_only_its_flags_parameter(template: Template, stack: TargetStack) -> None:
    ssm = [
        s
        for s in _statements(template)
        if any(str(a).startswith("ssm:") for a in _listed(s["Action"]))
    ]
    assert ssm
    for statement in ssm:
        assert all(not str(a).startswith("ssm:Put") for a in _listed(statement["Action"]))
        assert "*" not in _listed(statement["Resource"])


def test_public_attributes(stack: TargetStack) -> None:
    assert stack.alias.alias_name == "live"
    assert stack.function is stack.alias.version.lambda_
    assert stack.api_url.node.id == "ApiUrl"


class _Recorder:
    def __init__(self, returncode: int = 0, missing: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.returncode = returncode
        self.missing = missing

    def __call__(self, command: list[str], **kwargs: object) -> CompletedProcess:
        self.calls.append(command)
        if self.missing:
            raise FileNotFoundError(command[0])
        return CompletedProcess(command, self.returncode)


def test_local_bundler_installs_the_locked_service_for_arm64_into_the_output(
    tmp_path: Path,
) -> None:
    run = _Recorder()
    bundled = UvLocalBundler(SERVICE_DIR, run=run).try_bundle(
        str(tmp_path), image=DockerImage.from_registry("unused")
    )
    assert bundled is True
    export, install = run.calls
    assert export[:2] == ["uv", "export"]
    assert {"--frozen", "--no-dev", "--no-emit-workspace"} <= set(export)
    assert export[export.index("--package") + 1] == "orders"
    requirements = export[export.index("--output-file") + 1]
    assert install[:3] == ["uv", "pip", "install"]
    assert install[install.index("--requirements") + 1] == requirements
    assert install[install.index("--target") + 1] == str(tmp_path)
    assert install[install.index("--python-version") + 1] == "3.13"
    assert "aarch64" in install[install.index("--python-platform") + 1]
    assert install[-1] == str(SERVICE_DIR)


@pytest.mark.parametrize("run", [_Recorder(returncode=1), _Recorder(missing=True)])
def test_local_bundler_falls_back_to_docker_when_uv_fails(tmp_path: Path, run: _Recorder) -> None:
    bundler = UvLocalBundler(SERVICE_DIR, run=run)
    assert bundler.try_bundle(str(tmp_path), image=DockerImage.from_registry("unused")) is False
    assert len(run.calls) == 1


def _service(root: Path) -> tuple[Path, Path]:
    service = root / "services" / "orders"
    (service / "src" / "orders").mkdir(parents=True)
    (service / "src" / "orders" / "core.py").write_text("A = 1\n")
    (service / "pyproject.toml").write_text("[project]\nname = 'orders'\n")
    lock = root / "uv.lock"
    lock.write_text("version = 1\n")
    return service, lock


def test_asset_hash_is_stable_for_the_same_lock_and_source(tmp_path: Path) -> None:
    service, lock = _service(tmp_path)
    assert service_asset_hash(service, lock) == service_asset_hash(service, lock)


def test_asset_hash_changes_with_the_lock(tmp_path: Path) -> None:
    service, lock = _service(tmp_path)
    before = service_asset_hash(service, lock)
    lock.write_text("version = 1\n# bumped\n")
    assert service_asset_hash(service, lock) != before


def test_asset_hash_changes_with_the_source(tmp_path: Path) -> None:
    service, lock = _service(tmp_path)
    before = service_asset_hash(service, lock)
    (service / "src" / "orders" / "core.py").write_text("A = 2\n")
    assert service_asset_hash(service, lock) != before


def test_asset_hash_changes_when_a_file_moves(tmp_path: Path) -> None:
    service, lock = _service(tmp_path)
    before = service_asset_hash(service, lock)
    (service / "src" / "orders" / "core.py").rename(service / "src" / "orders" / "main.py")
    assert service_asset_hash(service, lock) != before


def test_asset_hash_ignores_tests_and_bytecode(tmp_path: Path) -> None:
    service, lock = _service(tmp_path)
    before = service_asset_hash(service, lock)
    (service / "tests").mkdir()
    (service / "tests" / "test_x.py").write_text("x = 1\n")
    (service / "src" / "orders" / "__pycache__").mkdir()
    (service / "src" / "orders" / "__pycache__" / "core.cpython-313.pyc").write_bytes(b"\0")
    assert service_asset_hash(service, lock) == before


def test_bundling_targets_arm64_locally_with_a_pinned_docker_fallback() -> None:
    options = service_bundling(SERVICE_DIR, WORKSPACE_ROOT)
    assert options.platform == "linux/arm64"
    assert isinstance(options.local, UvLocalBundler)
    script = options.command[-1]
    assert "uv export --frozen --package orders" in script
    assert "--requirements /tmp/requirements.txt" in script
    assert "--target /asset-output" in script
    assert script.endswith("services/orders")


def test_api_stage_writes_access_logs_to_a_week_log_group(template: Template) -> None:
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Stage",
        {
            "AccessLogSettings": Match.object_like(
                {
                    "DestinationArn": {
                        "Fn::GetAtt": [Match.string_like_regexp("ApiAccessLogs"), "Arn"]
                    }
                }
            )
        },
    )
    template.resource_count_is("AWS::Logs::LogGroup", 2)
    template.has_resource_properties("AWS::Logs::LogGroup", {"RetentionInDays": 7})


def test_api_stage_throttles_the_open_write_path(template: Template) -> None:
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Stage",
        {"DefaultRouteSettings": {"ThrottlingBurstLimit": 50, "ThrottlingRateLimit": 25}},
    )
