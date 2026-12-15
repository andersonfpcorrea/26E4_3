from inspect import signature
from json import dumps, loads
from os import X_OK, access
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from aws_cdk import App, DockerImage, Environment
from aws_cdk.assertions import Match, Template
from incident_responder.aws import env as names
from incident_responder.aws.analyst_server import REQUIRED_ENV as ANALYST_REQUIRED_ENV
from incident_responder.aws.api import APPROVERS_ENV
from incident_responder.aws.ingress import BURN_SUFFIXES, DETAIL_TYPE, SOURCE
from incident_responder.aws.worker import (
    ENCODING_ATTRIBUTE,
    KIND_ATTRIBUTE,
    LEASE_TTL,
    SECRET_ATTRIBUTE,
    TELEGRAM,
)
from incident_responder.aws.worker import REQUIRED_ENV as WORKER_REQUIRED_ENV
from incident_responder.config import DEFAULT_MODEL_ID, AppConfig, load_slos
from infra.agent import (
    ANALYST_TIMEOUT_SECONDS,
    EMBEDDING_MODEL_ID,
    LWA_LAYER_VERSION,
    WORKER_TIMEOUT_SECONDS,
    AgentStack,
    bedrock_model_arns,
)
from infra.bundle import (
    ANALYST,
    API,
    APP_DIR,
    WORKER,
    AgentLocalBundler,
    EditableBundleError,
    agent_asset_hash,
    agent_bundling,
    oversized_bundles,
    run_script,
)
from infra.slo import BURN_ALERTS
from infra.target import TargetStack
from primitives_aws.bedrock import BedrockEmbedder
from primitives_aws.dynamodb import create_tables
from primitives_aws.telegram import SECRET_HEADER

from infra.app import SLOS_FILE

SLOS = load_slos(SLOS_FILE, profile="production").slos
EMAIL = "ops@example.com"
LWA_DEFAULT = (
    f"arn:aws:lambda:us-east-1:753240598075:layer:LambdaAdapterLayerArm64:{LWA_LAYER_VERSION}"
)
WORLD_WRITES = {"ssm:PutParameter", "lambda:UpdateAlias", "lambda:PutFunctionConcurrency"}


def _build(context: dict | None = None) -> tuple[TargetStack, AgentStack]:
    app = App(context={"bundling": "off", "budget_email": EMAIL, **(context or {})})
    env = Environment(region="us-east-1")
    target = TargetStack(app, "OrdersTarget", slos=SLOS, env=env)
    agent = AgentStack(app, "IncidentAgent", target=target, env=env)
    return target, agent


@pytest.fixture(scope="module")
def stacks() -> tuple[TargetStack, AgentStack]:
    return _build()


@pytest.fixture(scope="module")
def stack(stacks: tuple[TargetStack, AgentStack]) -> AgentStack:
    return stacks[1]


@pytest.fixture(scope="module")
def template(stack: AgentStack) -> Template:
    return Template.from_stack(stack)


def _logical_id(stack: AgentStack, construct: object) -> str:
    return stack.resolve(construct.node.default_child.logical_id)


def _function(template: Template, stack: AgentStack, function: object) -> dict:
    return template.to_json()["Resources"][_logical_id(stack, function)]["Properties"]


def _env(template: Template, stack: AgentStack, function: object) -> dict:
    return _function(template, stack, function)["Environment"]["Variables"]


def _listed(value: object) -> list:
    return value if isinstance(value, list) else [value]


def _role_statements(template: Template, stack: AgentStack, function: object) -> list[dict]:
    role_id = _logical_id(stack, function.role)
    return [
        statement
        for policy in template.find_resources("AWS::IAM::Policy").values()
        if {"Ref": role_id} in policy["Properties"]["Roles"]
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]
    ]


def _actions(statements: list[dict]) -> set[str]:
    return {action for statement in statements for action in _listed(statement["Action"])}


def _statements_with(statements: list[dict], prefix: str) -> list[dict]:
    return [s for s in statements if any(str(a).startswith(prefix) for a in _listed(s["Action"]))]


class _RecordingDynamo:
    def __init__(self) -> None:
        self.created: dict[str, dict] = {}

    def get_paginator(self, name: str) -> "_RecordingDynamo":
        return self

    def paginate(self) -> list[dict]:
        return [{"TableNames": []}]

    def create_table(self, **definition: object) -> None:
        self.created[str(definition.pop("TableName"))] = definition

    def get_waiter(self, name: str) -> "_RecordingDynamo":
        return self

    def wait(self, **kwargs: object) -> None:
        return None


def _normalized(definition: dict) -> dict:
    indexes = [
        {
            "IndexName": index["IndexName"],
            "KeySchema": index["KeySchema"],
            "Projection": index["Projection"],
        }
        for index in definition.get("GlobalSecondaryIndexes", [])
    ]
    return {
        "BillingMode": definition["BillingMode"],
        "KeySchema": definition["KeySchema"],
        "AttributeDefinitions": sorted(
            definition["AttributeDefinitions"], key=lambda a: a["AttributeName"]
        ),
        "GlobalSecondaryIndexes": indexes,
    }


def test_tables_mirror_create_tables_exactly(template: Template, stack: AgentStack) -> None:
    client = _RecordingDynamo()
    create_tables(
        client,
        ledger=names.LEDGER_TABLE,
        leases=names.LEASES_TABLE,
        knowledge=names.KNOWLEDGE_TABLE,
        checkpoints=names.CHECKPOINTS_TABLE,
    )
    resources = template.to_json()["Resources"]
    env = _env(template, stack, stack.worker)
    template.resource_count_is("AWS::DynamoDB::Table", 4)
    for variable, expected in client.created.items():
        table = resources[env[variable]["Ref"]]["Properties"]
        assert _normalized(table) == _normalized(expected), variable


def test_tables_are_destroyed_with_the_stack(template: Template) -> None:
    for table in template.find_resources("AWS::DynamoDB::Table").values():
        assert table["DeletionPolicy"] == "Delete"
        assert table["UpdateReplacePolicy"] == "Delete"


def test_checkpoint_bucket_is_private_encrypted_and_emptied_on_delete(
    template: Template, stack: AgentStack
) -> None:
    template.resource_count_is("AWS::S3::Bucket", 1)
    bucket = next(iter(template.find_resources("AWS::S3::Bucket").values()))
    assert bucket["DeletionPolicy"] == "Delete"
    assert bucket["Properties"]["PublicAccessBlockConfiguration"] == {
        "BlockPublicAcls": True,
        "BlockPublicPolicy": True,
        "IgnorePublicAcls": True,
        "RestrictPublicBuckets": True,
    }
    assert bucket["Properties"]["BucketEncryption"]
    template.resource_count_is("Custom::S3AutoDeleteObjects", 1)
    template.has_resource_properties(
        "AWS::S3::BucketPolicy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Effect": "Deny",
                                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
                            }
                        )
                    ]
                )
            }
        },
    )
    env = _env(template, stack, stack.worker)
    assert env[names.CHECKPOINT_BUCKET] == {"Ref": _logical_id(stack, stack.bucket)}


def test_queue_outlasts_retries_and_dead_letters_after_three_receives(
    template: Template, stack: AgentStack
) -> None:
    resources = template.to_json()["Resources"]
    queue = resources[_logical_id(stack, stack.queue)]["Properties"]
    dlq_id = _logical_id(stack, stack.dead_letters)
    assert queue["VisibilityTimeout"] >= 5400
    assert queue["VisibilityTimeout"] >= 6 * WORKER_TIMEOUT_SECONDS
    assert queue["RedrivePolicy"] == {
        "deadLetterTargetArn": {"Fn::GetAtt": [dlq_id, "Arn"]},
        "maxReceiveCount": 3,
    }
    for logical_id in (_logical_id(stack, stack.queue), dlq_id):
        assert resources[logical_id]["Properties"]["SqsManagedSseEnabled"] is True
        assert resources[logical_id]["DeletionPolicy"] == "Delete"


def test_worker_may_shorten_the_visibility_of_failed_records_on_the_queue_only(
    template: Template, stack: AgentStack
) -> None:
    queue_arn = {"Fn::GetAtt": [_logical_id(stack, stack.queue), "Arn"]}
    explicit = [
        statement
        for statement in _role_statements(template, stack, stack.worker)
        if _listed(statement["Action"]) == ["sqs:ChangeMessageVisibility"]
    ]
    assert [statement["Resource"] for statement in explicit] == [queue_arn]
    assert not _statements_with(_role_statements(template, stack, stack.analyst), "sqs:")


def test_queue_policy_denies_insecure_transport(template: Template) -> None:
    template.has_resource_properties(
        "AWS::SQS::QueuePolicy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Effect": "Deny",
                                "Condition": {"Bool": {"aws:SecureTransport": "false"}},
                            }
                        )
                    ]
                )
            }
        },
    )


def test_every_function_runs_python_313_on_arm64(template: Template) -> None:
    functions = [
        f["Properties"]
        for f in template.find_resources("AWS::Lambda::Function").values()
        if f["Properties"].get("Runtime", "").startswith("python")
        and f["Properties"].get("Handler") != "index.handler"
    ]
    assert len(functions) == 3
    for props in functions:
        assert props["Runtime"] == "python3.13"
        assert props["Architectures"] == ["arm64"]


def test_worker_drains_the_queue_one_record_at_a_time(
    template: Template, stack: AgentStack
) -> None:
    props = _function(template, stack, stack.worker)
    assert props["Handler"] == "incident_responder.aws.worker.handler"
    assert props["Timeout"] == WORKER_TIMEOUT_SECONDS == 900
    assert props["Timeout"] <= LEASE_TTL
    assert "ReservedConcurrentExecutions" not in props
    template.resource_count_is("AWS::Lambda::EventSourceMapping", 1)
    template.has_resource_properties(
        "AWS::Lambda::EventSourceMapping",
        {
            "FunctionName": {"Ref": _logical_id(stack, stack.worker)},
            "EventSourceArn": {"Fn::GetAtt": [_logical_id(stack, stack.queue), "Arn"]},
            "BatchSize": 1,
            "ScalingConfig": {"MaximumConcurrency": 2},
            "FunctionResponseTypes": ["ReportBatchItemFailures"],
        },
    )


def test_worker_environment_names_what_build_worker_requires(
    template: Template, stacks: tuple[TargetStack, AgentStack]
) -> None:
    target, stack = stacks
    env = _env(template, stack, stack.worker)
    assert set(WORKER_REQUIRED_ENV) <= set(env)
    assert all(env[name] for name in WORKER_REQUIRED_ENV)
    assert env[names.SLOS_PATH] == "/var/task/config/slos.yaml"
    assert env[names.APP_CONFIG_PATH] == "/var/task/config/app.yaml"
    assert env[names.SLO_PROFILE] == "production"
    assert env[names.ORDERS_ALIAS] == "live"
    assert env[names.TELEGRAM_SECRET_ARN] == {"Ref": _logical_id(stack, stack.telegram_secret)}
    assert env[names.EVENTS_ANALYST_URL] == {
        "Fn::GetAtt": [_logical_id(stack, stack.analyst_url), "FunctionUrl"]
    }
    assert names.MODEL_IDS not in env
    assert names.REGION not in env


def test_api_runs_inline_like_the_worker_behind_the_web_adapter(
    template: Template, stack: AgentStack
) -> None:
    props = _function(template, stack, stack.api)
    env = props["Environment"]["Variables"]
    worker_env = _env(template, stack, stack.worker)
    assert props["Handler"] == "run.sh"
    assert props["Timeout"] == 900
    assert props["Layers"] == [LWA_DEFAULT]
    assert {k: v for k, v in env.items() if k in worker_env} == worker_env
    assert env["AWS_LAMBDA_EXEC_WRAPPER"] == "/opt/bootstrap"
    assert env["AWS_LWA_INVOKE_MODE"] == "response_stream"
    assert env["AWS_LWA_PORT"] == "8080"
    assert loads(env[APPROVERS_ENV]) == {}
    url = template.to_json()["Resources"][_logical_id(stack, stack.api_url)]["Properties"]
    assert url["AuthType"] == "AWS_IAM"
    assert url["InvokeMode"] == "RESPONSE_STREAM"
    assert url["TargetFunctionArn"] == {"Fn::GetAtt": [_logical_id(stack, stack.api), "Arn"]}


def test_api_and_worker_hold_the_same_permissions(template: Template, stack: AgentStack) -> None:
    worker = _role_statements(template, stack, stack.worker)
    api = _role_statements(template, stack, stack.api)
    sqs_consumer = {
        "sqs:ReceiveMessage",
        "sqs:ChangeMessageVisibility",
        "sqs:GetQueueUrl",
        "sqs:DeleteMessage",
        "sqs:GetQueueAttributes",
    }
    assert _actions(worker) - sqs_consumer == _actions(api)


def test_api_approvers_come_from_context() -> None:
    _, stack = _build({"api_approvers": '{"arn:aws:iam::1:role/oncall": "on-call"}'})
    env = _env(Template.from_stack(stack), stack, stack.api)
    assert loads(env[APPROVERS_ENV]) == {"arn:aws:iam::1:role/oncall": "on-call"}


def test_json_context_values_may_arrive_as_objects() -> None:
    approvers = {"arn:aws:iam::1:role/oncall": "on-call"}
    models = {"commander": "amazon.nova-lite-v1:0"}
    _, stack = _build({"api_approvers": approvers, "model_ids": models})
    template = Template.from_stack(stack)
    assert loads(_env(template, stack, stack.api)[APPROVERS_ENV]) == approvers
    assert loads(_env(template, stack, stack.worker)[names.MODEL_IDS]) == models


def test_analyst_is_buffered_and_times_out_before_the_remote_actor(
    template: Template, stack: AgentStack
) -> None:
    props = _function(template, stack, stack.analyst)
    env = props["Environment"]["Variables"]
    config = AppConfig()
    assert props["Handler"] == "run.sh"
    assert props["Timeout"] == ANALYST_TIMEOUT_SECONDS == 90
    assert ANALYST_TIMEOUT_SECONDS < config.remote_timeout < config.watchdog_timeout
    assert props["Layers"] == [LWA_DEFAULT]
    assert set(ANALYST_REQUIRED_ENV) <= set(env)
    assert env["AWS_LAMBDA_EXEC_WRAPPER"] == "/opt/bootstrap"
    assert env["AWS_LWA_INVOKE_MODE"] == "buffered"
    assert names.TELEGRAM_SECRET_ARN not in env
    assert names.LEDGER_TABLE not in env
    url = template.to_json()["Resources"][_logical_id(stack, stack.analyst_url)]["Properties"]
    assert url["AuthType"] == "AWS_IAM"
    assert url["InvokeMode"] == "BUFFERED"


def test_web_adapter_layer_comes_from_context() -> None:
    arn = "arn:aws:lambda:us-east-1:753240598075:layer:LambdaAdapterLayerArm64:99"
    _, stack = _build({"lwa_layer_arn": arn})
    template = Template.from_stack(stack)
    assert _function(template, stack, stack.api)["Layers"] == [arn]
    assert _function(template, stack, stack.analyst)["Layers"] == [arn]


def _invokes(statement: dict) -> bool:
    return any(
        a in {"lambda:InvokeFunction", "lambda:InvokeFunctionUrl", "lambda:*"}
        for a in _listed(statement["Action"])
    )


def _targets(statement: dict, logical_id: str) -> bool:
    return logical_id in str(statement.get("Resource"))


def test_http_functions_are_invocable_only_through_their_function_url(
    template: Template, stack: AgentStack
) -> None:
    resources = template.to_json()["Resources"]
    for function in (stack.api, stack.analyst):
        logical_id = _logical_id(stack, function)
        for resource in resources.values():
            if resource["Type"] == "AWS::Lambda::Permission" and logical_id in str(
                resource["Properties"]["FunctionName"]
            ):
                props = resource["Properties"]
                assert (
                    props["Action"] == "lambda:InvokeFunctionUrl"
                    and props.get("FunctionUrlAuthType") == "AWS_IAM"
                ) or (
                    props["Action"] == "lambda:InvokeFunction"
                    and props.get("InvokedViaFunctionUrl") is True
                ), props
            if resource["Type"] == "AWS::Lambda::EventSourceMapping":
                assert logical_id not in str(resource["Properties"]["FunctionName"])
        for policy in template.find_resources("AWS::IAM::Policy").values():
            for statement in policy["Properties"]["PolicyDocument"]["Statement"]:
                if not (_invokes(statement) and _targets(statement, logical_id)):
                    continue
                if "lambda:InvokeFunctionUrl" in _listed(statement["Action"]):
                    assert _listed(statement["Action"]) == ["lambda:InvokeFunctionUrl"]
                    continue
                assert statement["Condition"] == {
                    "Bool": {"lambda:InvokedViaFunctionUrl": "true"}
                }, statement


def test_no_resource_policy_names_the_http_functions(template: Template, stack: AgentStack) -> None:
    ids = {_logical_id(stack, stack.api), _logical_id(stack, stack.analyst)}
    naming = [
        resource
        for resource in template.find_resources("AWS::Lambda::Permission").values()
        if any(i in str(resource["Properties"]["FunctionName"]) for i in ids)
    ]
    assert len(naming) == 0


def test_dead_letter_queue_arn_output_names_the_dlq(template: Template, stack: AgentStack) -> None:
    output = template.to_json()["Outputs"]["DeadLetterQueueArn"]
    assert output["Value"] == {"Fn::GetAtt": [_logical_id(stack, stack.dead_letters), "Arn"]}


def test_only_the_analyst_url_is_granted_and_only_to_worker_and_api(
    template: Template, stack: AgentStack
) -> None:
    api_id = _logical_id(stack, stack.api)
    analyst_id = _logical_id(stack, stack.analyst)
    for function in (stack.worker, stack.api):
        invokes = [s for s in _role_statements(template, stack, function) if _invokes(s)]
        assert invokes
        assert all(_targets(s, analyst_id) for s in invokes)
        assert not any(_targets(s, api_id) for s in invokes)
    assert not [s for s in _role_statements(template, stack, stack.analyst) if _invokes(s)]


def test_burn_alarms_reach_the_queue(template: Template, stack: AgentStack) -> None:
    assert BURN_SUFFIXES == tuple(f"-{alert.suffix}" for alert in BURN_ALERTS)
    template.has_resource_properties(
        "AWS::Events::Rule",
        {
            "EventPattern": {
                "source": [SOURCE],
                "detail-type": [DETAIL_TYPE],
                "detail": {
                    "alarmName": [{"suffix": suffix} for suffix in BURN_SUFFIXES],
                    "state": {"value": ["ALARM"]},
                },
            },
            "State": "ENABLED",
            "Targets": [
                Match.object_like({"Arn": {"Fn::GetAtt": [_logical_id(stack, stack.queue), "Arn"]}})
            ],
        },
    )


def _schedule(template: Template) -> dict:
    schedules = template.find_resources("AWS::Scheduler::Schedule")
    assert len(schedules) == 1
    return next(iter(schedules.values()))["Properties"]


def test_tick_schedule_is_enabled_by_default(template: Template, stack: AgentStack) -> None:
    schedule = _schedule(template)
    assert schedule["ScheduleExpression"] == "rate(1 minute)"
    assert schedule["State"] == "ENABLED"
    assert schedule["Target"]["Arn"] == {"Fn::GetAtt": [_logical_id(stack, stack.queue), "Arn"]}
    assert loads(schedule["Target"]["Input"]) == {"kind": "tick"}


@pytest.mark.parametrize(("ticks", "state"), [("on", "ENABLED"), ("off", "DISABLED")])
def test_ticks_context_off_disables_the_schedule(ticks: str, state: str) -> None:
    _, stack = _build({"ticks": ticks})
    assert _schedule(Template.from_stack(stack))["State"] == state


def test_telegram_webhook_goes_straight_to_the_queue(template: Template, stack: AgentStack) -> None:
    routes = template.find_resources("AWS::ApiGatewayV2::Route")
    assert [r["Properties"]["RouteKey"] for r in routes.values()] == ["POST /telegram"]
    template.resource_count_is("AWS::ApiGatewayV2::Authorizer", 0)
    integrations = template.find_resources("AWS::ApiGatewayV2::Integration")
    assert len(integrations) == 1
    props = next(iter(integrations.values()))["Properties"]
    assert props["IntegrationType"] == "AWS_PROXY"
    assert props["IntegrationSubtype"] == "SQS-SendMessage"
    parameters = props["RequestParameters"]
    assert parameters["QueueUrl"] == {"Ref": _logical_id(stack, stack.queue)}
    assert parameters["MessageBody"] == "$request.body"
    assert loads(parameters["MessageAttributes"]) == {
        KIND_ATTRIBUTE: {"DataType": "String", "StringValue": TELEGRAM},
        SECRET_ATTRIBUTE: {
            "DataType": "String",
            "StringValue": "${request.header." + SECRET_HEADER + "}",
        },
        ENCODING_ATTRIBUTE: {"DataType": "String", "StringValue": "text"},
    }


def test_telegram_route_is_throttled_and_logged(template: Template) -> None:
    template.has_resource_properties(
        "AWS::ApiGatewayV2::Stage",
        {
            "DefaultRouteSettings": {"ThrottlingBurstLimit": 5, "ThrottlingRateLimit": 1},
            "AccessLogSettings": Match.object_like({"DestinationArn": Match.any_value()}),
        },
    )


def test_telegram_integration_role_may_only_send_to_the_queue(
    template: Template, stack: AgentStack
) -> None:
    integration = next(iter(template.find_resources("AWS::ApiGatewayV2::Integration").values()))
    role_id = integration["Properties"]["CredentialsArn"]["Fn::GetAtt"][0]
    statements = [
        statement
        for policy in template.find_resources("AWS::IAM::Policy").values()
        if {"Ref": role_id} in policy["Properties"]["Roles"]
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]
    ]
    assert _actions(statements) == {"sqs:SendMessage"}
    assert all(
        s["Resource"] == {"Fn::GetAtt": [_logical_id(stack, stack.queue), "Arn"]}
        for s in statements
    )


def test_secrets_hold_placeholders_and_are_destroyed(template: Template) -> None:
    secrets = template.find_resources("AWS::SecretsManager::Secret")
    assert len(secrets) == 2
    for secret in secrets.values():
        assert secret["DeletionPolicy"] == "Delete"
        assert "GenerateSecretString" not in secret["Properties"]
        assert secret["Properties"]["SecretString"] in {"{}", "unset"}


def test_worker_and_api_read_both_secrets_and_the_analyst_none(
    template: Template, stack: AgentStack
) -> None:
    secret_ids = {_logical_id(stack, s) for s in (stack.telegram_secret, stack.langsmith_secret)}
    for function in (stack.worker, stack.api):
        reads = _statements_with(_role_statements(template, stack, function), "secretsmanager:")
        assert {r["Resource"]["Ref"] for r in reads} == secret_ids
        assert _actions(reads) == {"secretsmanager:GetSecretValue", "secretsmanager:DescribeSecret"}
    assert not _statements_with(_role_statements(template, stack, stack.analyst), "secretsmanager:")


def _resource_ids(statements: list[dict]) -> set[str]:
    found = set()
    for statement in statements:
        for resource in _listed(statement["Resource"]):
            text = str(resource)
            found.add(text)
    return found


def test_worker_reaches_only_its_own_tables_and_bucket(
    template: Template, stack: AgentStack
) -> None:
    statements = _role_statements(template, stack, stack.worker)
    tables = {_logical_id(stack, t) for t in stack.tables.values()}
    for statement in _statements_with(statements, "dynamodb:"):
        for resource in _listed(statement["Resource"]):
            assert resource != "*"
            assert any(t in str(resource) for t in tables)
    objects = _statements_with(statements, "s3:")
    assert _actions(objects) == {"s3:GetObject", "s3:PutObject", "s3:DeleteObject"}
    for statement in objects:
        for resource in _listed(statement["Resource"]):
            assert _logical_id(stack, stack.bucket) in str(resource)


def test_worker_world_surface_is_scoped_to_the_orders_service(
    template: Template, stacks: tuple[TargetStack, AgentStack]
) -> None:
    target, stack = stacks
    statements = _role_statements(template, stack, stack.worker)
    lambda_statements = [s for s in _statements_with(statements, "lambda:") if not _invokes(s)]
    assert _actions(lambda_statements) == {
        "lambda:GetAlias",
        "lambda:ListVersionsByFunction",
        "lambda:UpdateAlias",
        "lambda:PutFunctionConcurrency",
    }
    for statement in lambda_statements:
        assert "OrdersFunction" in str(statement["Resource"])
        assert "*" not in _listed(statement["Resource"])
    ssm = _statements_with(statements, "ssm:")
    assert _actions(ssm) == {"ssm:GetParameter", "ssm:PutParameter"}
    assert all("FaultFlags" in str(s["Resource"]) for s in ssm)
    start = [s for s in statements if "logs:StartQuery" in _listed(s["Action"])]
    assert len(start) == 1
    assert _listed(start[0]["Action"]) == ["logs:StartQuery"]
    assert "OrdersLogs" in str(start[0]["Resource"])
    unscoped = [s for s in statements if s["Resource"] == "*"]
    assert _actions(unscoped) == {
        "logs:GetQueryResults",
        "logs:StopQuery",
        "cloudwatch:GetMetricData",
    }


def _bedrock(statements: list[dict]) -> list[dict]:
    return _statements_with(statements, "bedrock:")


def test_worker_invokes_only_the_configured_models_and_the_embedder(
    template: Template, stack: AgentStack
) -> None:
    statements = _bedrock(_role_statements(template, stack, stack.worker))
    assert _actions(statements) == {
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
    }
    resources = {str(r) for s in statements for r in _listed(s["Resource"])}
    assert all("*" not in r for r in resources)
    assert any(f"foundation-model/{DEFAULT_MODEL_ID}" in r for r in resources)
    assert any(f"foundation-model/{EMBEDDING_MODEL_ID}" in r for r in resources)
    assert len(resources) == 2


def test_embedding_model_matches_the_adapter_default() -> None:
    default = signature(BedrockEmbedder).parameters["model_id"].default
    assert EMBEDDING_MODEL_ID == default


def test_model_ids_context_overrides_models_and_their_grants() -> None:
    override = '{"commander": "us.amazon.nova-pro-v1:0"}'
    _, stack = _build({"model_ids": override})
    template = Template.from_stack(stack)
    assert _env(template, stack, stack.worker)[names.MODEL_IDS] == override
    resources = {
        str(r)
        for s in _bedrock(_role_statements(template, stack, stack.worker))
        for r in _listed(s["Resource"])
    }
    assert any("inference-profile/us.amazon.nova-pro-v1:0" in r for r in resources)
    assert any("foundation-model/amazon.nova-pro-v1:0" in r for r in resources)


def test_bedrock_model_arns_handle_plain_ids_and_inference_profiles() -> None:
    assert bedrock_model_arns(
        "amazon.nova-micro-v1:0", partition="aws", region="us-east-1", account="1"
    ) == ["arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0"]
    assert bedrock_model_arns(
        "us.amazon.nova-pro-v1:0", partition="aws", region="us-east-1", account="1"
    ) == [
        "arn:aws:bedrock:us-east-1:1:inference-profile/us.amazon.nova-pro-v1:0",
        "arn:aws:bedrock:*::foundation-model/amazon.nova-pro-v1:0",
    ]


def test_analyst_holds_logs_insights_on_the_orders_log_group_and_its_model_only(
    template: Template, stack: AgentStack
) -> None:
    statements = _role_statements(template, stack, stack.analyst)
    actions = _actions(statements)
    assert not actions & WORLD_WRITES
    assert not {a for a in actions if a.startswith(("dynamodb:", "s3:", "sqs:", "ssm:"))}
    assert not {a for a in actions if a.startswith(("lambda:", "cloudwatch:"))}
    (start,) = [s for s in statements if "logs:StartQuery" in _listed(s["Action"])]
    assert _listed(start["Action"]) == ["logs:StartQuery"]
    assert "OrdersLogs" in str(start["Resource"])
    unscoped = [s for s in statements if s["Resource"] == "*"]
    assert _actions(unscoped) == {"logs:GetQueryResults", "logs:StopQuery"}
    assert {a for a in actions if a.startswith("logs:")} == {
        "logs:StartQuery",
        "logs:GetQueryResults",
        "logs:StopQuery",
    }
    resources = {str(r) for s in _bedrock(statements) for r in _listed(s["Resource"])}
    assert len(resources) == 1
    assert f"foundation-model/{DEFAULT_MODEL_ID}" in next(iter(resources))


def test_monthly_budget_alerts_at_10_and_25_usd(template: Template) -> None:
    template.resource_count_is("AWS::Budgets::Budget", 1)
    budget = next(iter(template.find_resources("AWS::Budgets::Budget").values()))["Properties"]
    assert budget["Budget"]["BudgetType"] == "COST"
    assert budget["Budget"]["TimeUnit"] == "MONTHLY"
    assert budget["Budget"]["BudgetLimit"] == {"Amount": 30, "Unit": "USD"}
    alerts = sorted(
        (
            n["Notification"]["Threshold"],
            n["Notification"]["NotificationType"],
            n["Notification"]["ThresholdType"],
            n["Notification"]["ComparisonOperator"],
            tuple((s["SubscriptionType"], s["Address"]) for s in n["Subscribers"]),
        )
        for n in budget["NotificationsWithSubscribers"]
    )
    assert alerts == [
        (10, "ACTUAL", "ABSOLUTE_VALUE", "GREATER_THAN", (("EMAIL", EMAIL),)),
        (25, "ACTUAL", "ABSOLUTE_VALUE", "GREATER_THAN", (("EMAIL", EMAIL),)),
    ]


def test_budget_email_is_required() -> None:
    app = App(context={"bundling": "off"})
    target = TargetStack(app, "OrdersTarget", slos=SLOS)
    with pytest.raises(ValueError, match="budget_email"):
        AgentStack(app, "IncidentAgent", target=target)


def test_log_groups_keep_a_week_and_are_destroyed(template: Template, stack: AgentStack) -> None:
    groups = template.find_resources("AWS::Logs::LogGroup")
    assert len(groups) == 4
    for group in groups.values():
        assert group["Properties"]["RetentionInDays"] == 7
        assert group["DeletionPolicy"] == "Delete"
    for function in (stack.worker, stack.api, stack.analyst):
        assert _function(template, stack, function)["LoggingConfig"]["LogGroup"]["Ref"] in groups


def test_outputs_name_what_the_runbook_uses(template: Template) -> None:
    outputs = set(template.to_json()["Outputs"])
    assert {
        "ApiUrl",
        "AnalystUrl",
        "TelegramWebhookUrl",
        "TelegramSecretArn",
        "LangSmithSecretArn",
        "KnowledgeTable",
        "DeadLetterQueueUrl",
        "DeadLetterQueueArn",
        "ApiFunctionArn",
    } <= outputs


class _Recorder:
    def __init__(self, returncode: int = 0, missing: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.cwds: list[object] = []
        self.returncode = returncode
        self.missing = missing

    def __call__(self, command: list[str], **kwargs: object) -> CompletedProcess:
        self.calls.append(command)
        self.cwds.append(kwargs.get("cwd"))
        if self.missing:
            raise FileNotFoundError(command[0])
        return CompletedProcess(command, self.returncode)


@pytest.mark.parametrize(("entry", "extra"), [(WORKER, None), (API, None), (ANALYST, "analyst")])
def test_local_bundler_installs_the_locked_app_for_arm64(
    tmp_path: Path, entry: object, extra: str | None
) -> None:
    run = _Recorder()
    assert AgentLocalBundler(entry, run=run).try_bundle(
        str(tmp_path), image=DockerImage.from_registry("unused")
    )
    export, install = run.calls
    assert export[:2] == ["uv", "export"]
    assert {"--frozen", "--no-dev", "--no-editable", "--no-hashes"} <= set(export)
    assert "--no-emit-workspace" not in export
    assert export[export.index("--package") + 1] == "incident-responder"
    if extra is None:
        assert "--extra" not in export
    else:
        assert export[export.index("--extra") + 1] == extra
    requirements = export[export.index("--output-file") + 1]
    assert install[:3] == ["uv", "pip", "install"]
    assert install[install.index("--requirements") + 1] == requirements
    assert install[install.index("--target") + 1] == str(tmp_path)
    assert install[install.index("--python-version") + 1] == "3.13"
    assert install[install.index("--python-platform") + 1] == "aarch64-manylinux_2_28"
    no_binary = {install[i + 1] for i, arg in enumerate(install) if arg == "--no-binary"}
    assert no_binary == {"incident-responder", "primitives", "primitives-aws"}
    assert "--no-sources" in install
    assert "--no-cache" in install
    assert all(Path(str(cwd)) == APP_DIR.parents[1] for cwd in run.cwds)
    for name in ("slos.yaml", "app.yaml"):
        assert (tmp_path / "config" / name).read_bytes() == (APP_DIR / "config" / name).read_bytes()


def test_local_bundler_writes_an_executable_run_script_for_http_entries(tmp_path: Path) -> None:
    for entry, folder in ((API, "api"), (ANALYST, "analyst"), (WORKER, "worker")):
        output = tmp_path / folder
        output.mkdir()
        AgentLocalBundler(entry, run=_Recorder()).try_bundle(
            str(output), image=DockerImage.from_registry("unused")
        )
        script = output / "run.sh"
        if entry is WORKER:
            assert not script.exists()
            continue
        assert script.read_text() == run_script(entry)
        assert access(script, X_OK)


class _EditableInstaller(_Recorder):
    def __call__(self, command: list[str], **kwargs: object) -> CompletedProcess:
        if command[:3] == ["uv", "pip", "install"]:
            target = Path(command[command.index("--target") + 1])
            (target / "_editable_impl_primitives.pth").write_text("/Users/dev/packages\n")
        return super().__call__(command, **kwargs)


def test_local_bundler_refuses_a_bundle_with_editable_installs(tmp_path: Path) -> None:
    with pytest.raises(EditableBundleError, match="_editable_impl_primitives.pth"):
        AgentLocalBundler(WORKER, run=_EditableInstaller()).try_bundle(
            str(tmp_path), image=DockerImage.from_registry("unused")
        )
    assert not (tmp_path / "config").exists()


def test_run_scripts_serve_the_app_factories_on_the_adapter_port() -> None:
    assert run_script(API).startswith("#!/bin/bash\n")
    assert (
        "exec python -m uvicorn --factory --port=$AWS_LWA_PORT "
        "incident_responder.aws.api:app_from_environ"
    ) in run_script(API)
    assert "incident_responder.aws.analyst_server:app\n" in run_script(ANALYST)


@pytest.mark.parametrize("run", [_Recorder(returncode=1), _Recorder(missing=True)])
def test_local_bundler_falls_back_to_docker_when_uv_fails(tmp_path: Path, run: _Recorder) -> None:
    bundler = AgentLocalBundler(ANALYST, run=run)
    assert bundler.try_bundle(str(tmp_path), image=DockerImage.from_registry("unused")) is False
    assert len(run.calls) == 1
    assert not (tmp_path / "config").exists()


def test_docker_fallback_runs_the_same_locked_steps_and_staging() -> None:
    options = agent_bundling(ANALYST)
    assert options.platform == "linux/arm64"
    assert isinstance(options.local, AgentLocalBundler)
    script = options.command[-1]
    assert "uv export --frozen --package incident-responder" in script
    assert "--extra analyst" in script
    assert "--target /asset-output" in script
    assert "aarch64-manylinux_2_28" in script
    assert "apps/incident_responder/config/slos.yaml /asset-output/config/" in script
    assert "chmod 755 /asset-output/run.sh" in script
    assert "--extra" not in agent_bundling(WORKER).command[-1]
    assert "run.sh" not in agent_bundling(WORKER).command[-1]


def test_asset_hashes_differ_per_entry_and_are_stable() -> None:
    hashes = {entry.name: agent_asset_hash(entry) for entry in (WORKER, API, ANALYST)}
    assert len(set(hashes.values())) == 3
    assert agent_asset_hash(API) == hashes["api"]


def _asset(root: Path, name: str, megabytes: float) -> None:
    folder = root / f"asset.{name}"
    (folder / "pkg").mkdir(parents=True)
    (folder / "pkg" / "blob").write_bytes(b"\0" * int(megabytes * 1024 * 1024))


def test_oversized_bundles_counts_the_layer_estimate(tmp_path: Path) -> None:
    _asset(tmp_path, "small", 100)
    _asset(tmp_path, "edge", 219.5)
    _asset(tmp_path, "big", 225)
    (tmp_path / "asset.file.zip").write_bytes(b"\0")
    found = oversized_bundles(tmp_path, limit_mb=230, layer_mb=10)
    assert [(name, round(size)) for name, size in found] == [("asset.big", 235)]


def test_oversized_bundles_is_empty_for_a_missing_assembly(tmp_path: Path) -> None:
    assert oversized_bundles(tmp_path / "absent") == []


def test_langsmith_project_defaults_and_tracing_is_off(
    template: Template, stacks: tuple[TargetStack, AgentStack]
) -> None:
    _, stack = stacks
    for function in (stack.worker, stack.api):
        env = _env(template, stack, function)
        assert env["LANGSMITH_PROJECT"] == "26E4_3"
        assert "LANGSMITH_SECRET_ARN" in env
        assert "LANGSMITH_TRACING" not in env
        assert "LANGCHAIN_CALLBACKS_BACKGROUND" not in env
        assert "LANGSMITH_PROJECT_URL" not in env


def test_langsmith_tracing_and_project_are_opt_in_through_context() -> None:
    url = "https://smith.langchain.com/o/org-1/projects/p/proj-1"
    _, stack = _build(
        {
            "langsmith_tracing": "true",
            "langsmith_project": "demo",
            "langsmith_project_url": url,
        }
    )
    template = Template.from_stack(stack)
    for function in (stack.worker, stack.api):
        env = _env(template, stack, function)
        assert env["LANGSMITH_TRACING"] == "true"
        assert env["LANGSMITH_PROJECT"] == "demo"
        assert env["LANGCHAIN_CALLBACKS_BACKGROUND"] == "false"
        assert env["LANGSMITH_PROJECT_URL"] == url


def test_the_deployed_worker_and_api_run_the_events_analyst_remotely(
    template: Template, stacks: tuple[TargetStack, AgentStack]
) -> None:
    _, stack = stacks
    for function in (stack.worker, stack.api):
        assert _env(template, stack, function)[names.EVENTS_ANALYST] == "remote"
    assert names.EVENTS_ANALYST not in _env(template, stack, stack.analyst)


def test_dead_letter_depth_alarms_without_actions(template: Template, stack: AgentStack) -> None:
    alarms = template.find_resources("AWS::CloudWatch::Alarm")
    assert len(alarms) == 1
    alarm = next(iter(alarms.values()))["Properties"]
    assert alarm["AlarmName"] == "incident-agent-dead-letters"
    assert alarm["Namespace"] == "AWS/SQS"
    assert alarm["MetricName"] == "ApproximateNumberOfMessagesVisible"
    assert alarm["Dimensions"] == [
        {
            "Name": "QueueName",
            "Value": {"Fn::GetAtt": [_logical_id(stack, stack.dead_letters), "QueueName"]},
        }
    ]
    assert alarm["Statistic"] == "Maximum"
    assert alarm["Threshold"] == 1
    assert alarm["ComparisonOperator"] == "GreaterThanOrEqualToThreshold"
    assert alarm["TreatMissingData"] == "notBreaching"
    for actions in ("AlarmActions", "OKActions", "InsufficientDataActions"):
        assert actions not in alarm


def test_dead_letter_alarm_is_on_the_agent_dashboard(template: Template) -> None:
    dashboards = template.find_resources("AWS::CloudWatch::Dashboard")
    assert len(dashboards) == 1
    dashboard = next(iter(dashboards.values()))["Properties"]
    assert dashboard["DashboardName"] == "incident-agent"
    body = dumps(dashboard["DashboardBody"])
    assert "Dead letters" in body
    assert "alarms" in body
