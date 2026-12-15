"""The deployed incident responder: three Lambdas around one queue, and a cost guard.

Every door feeds one SQS queue that the worker drains one record at a time:

- burn alarms, from an EventBridge rule on the default bus matching the composite burn
  alarms of the SLO stack entering ALARM (the suffixes come from the app's ingress module);
- Telegram webhook updates, from an HTTP API route `POST /telegram` that sends the raw body
  straight to the queue (no Lambda in the path) with the message attributes `kind=telegram`,
  `secret_token` (the `x-telegram-bot-api-secret-token` header) and `body_encoding=text`;
- runtime ticks, from an EventBridge Scheduler schedule `rate(1 minute)` whose body is
  `{"kind": "tick"}`, enabled unless the context sets `ticks=off` (P4-R26: approval
  reminders after 5 minutes and expiry after 30 need them; about 43,000 invocations a month).

The webhook secret is verified in the worker, not by an API Gateway authorizer: an
authorizer would be one more Lambda for a check the worker already makes before any effect,
and a forged update is dropped there. The route is throttled; a request without the
header maps to an empty attribute value, which SQS is expected to reject.

The worker (SQS handler, batch size 1, at most 2 concurrent batches, partial batch failure
reports, 900 s timeout matching the runtime's lease, and its own grant of
sqs:ChangeMessageVisibility on the queue, with which it retries a failed record after a
minute, P4-R27) and the api (LangServe behind the Lambda
Web Adapter, response streaming, IAM-auth Function URL) run the same inline system and hold
the same permissions (P4-R19): their own four tables and checkpoint bucket, the orders
service surface (alias moves, version listing, reserved concurrency, the fault flags
parameter, Logs Insights on its log group, CloudWatch metrics), Bedrock on the configured
model ids only, and read access to the Telegram and LangSmith secrets. The analyst (Strands
over A2A behind the adapter, buffered IAM-auth Function URL, 90 s timeout, under the remote
actor's 100 s and the watchdog's 120 s) holds only what its event queries use, Logs Insights
on the orders log group, and its own model.
Its own URL is not in its environment (that would be a CloudFormation cycle), so its A2A
agent card advertises the server default rather than the Function URL; callers use the URL
they are configured with. Its URL is the only one the worker and api may invoke; the api
and analyst functions can be invoked only through their Function URLs (P4-R20).

A CloudWatch alarm with no actions goes to ALARM while any record waits in the dead-letter
queue and shows on the `incident-agent` dashboard (P4-R27 deferred it to Plan 5).

The secrets are created holding placeholders (values are put out of band, see the runbook);
the Telegram placeholder `{}` makes the worker refuse to start until the real secret is put.
The `budget_email` context value is required: an AWS Budgets monthly cost budget of USD 30
alerts it when actual spend passes USD 10 and USD 25. Every stateful resource is destroyed
with the stack.
"""

from json import dumps
from typing import Any

from aws_cdk import CfnOutput, Duration, RemovalPolicy, SecretValue, Stack
from aws_cdk.aws_apigatewayv2 import CfnStage, HttpApi, HttpMethod, ParameterMapping
from aws_cdk.aws_apigatewayv2_integrations import HttpSqsIntegration
from aws_cdk.aws_budgets import CfnBudget
from aws_cdk.aws_cloudwatch import (
    Alarm,
    AlarmStatusWidget,
    ComparisonOperator,
    Dashboard,
    GraphWidget,
    HorizontalAnnotation,
    Stats,
    TreatMissingData,
)
from aws_cdk.aws_dynamodb import Attribute, AttributeType, BillingMode, ProjectionType, Table
from aws_cdk.aws_events import EventPattern, Rule
from aws_cdk.aws_events_targets import SqsQueue
from aws_cdk.aws_iam import Effect, IGrantable, PolicyStatement
from aws_cdk.aws_lambda import (
    Architecture,
    Function,
    FunctionUrlAuthType,
    InvokeMode,
    LayerVersion,
    Runtime,
)
from aws_cdk.aws_lambda_event_sources import SqsEventSource
from aws_cdk.aws_logs import LogGroup, RetentionDays
from aws_cdk.aws_s3 import BlockPublicAccess, Bucket, BucketEncryption
from aws_cdk.aws_scheduler import Schedule, ScheduleExpression, ScheduleTargetInput
from aws_cdk.aws_scheduler_targets import SqsSendMessage
from aws_cdk.aws_secretsmanager import Secret
from aws_cdk.aws_sqs import DeadLetterQueue, Queue, QueueEncryption
from cdk_nag import NagPackSuppression, NagSuppressions, RegexAppliesTo
from constructs import Construct
from incident_responder.aws import env as names
from incident_responder.aws.api import APPROVERS_ENV
from incident_responder.aws.ingress import BURN_SUFFIXES, DETAIL_TYPE, SOURCE
from incident_responder.aws.worker import (
    ENCODING_ATTRIBUTE,
    KIND_ATTRIBUTE,
    SECRET_ATTRIBUTE,
    TELEGRAM,
)
from primitives_aws.telegram import SECRET_HEADER

from infra.bundle import ANALYST, API, APP_DIR, WORKER, AgentEntry, agent_code, config_path
from infra.target import TargetStack

WORKER_TIMEOUT_SECONDS = 900
ANALYST_TIMEOUT_SECONDS = 90
QUEUE_VISIBILITY_SECONDS = 6 * WORKER_TIMEOUT_SECONDS
MAX_RECEIVE_COUNT = 3
WORKER_BATCH_SIZE = 1
WORKER_MAX_CONCURRENCY = 2
MEMORY_MB = 1024
LWA_ACCOUNT = "753240598075"
LWA_LAYER_VERSION = 30
LWA_PORT = "8080"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
ANALYST_ROLE = "events-analyst"
INFERENCE_PROFILE_PREFIXES = ("us.", "eu.", "apac.", "jp.", "au.", "ca.", "us-gov.", "global.")
BUDGET_LIMIT_USD = 30
BUDGET_ALERTS_USD = (10, 25)
TELEGRAM_PATH = "/telegram"
TELEGRAM_BURST = 5
TELEGRAM_RATE = 1
BODY_ENCODING = "text"
TELEGRAM_PLACEHOLDER = "{}"
DASHBOARD_NAME = "incident-agent"
DEAD_LETTER_ALARM = "incident-agent-dead-letters"
LANGSMITH_PLACEHOLDER = "unset"
LANGSMITH_SECRET_ARN = "LANGSMITH_SECRET_ARN"
LANGSMITH_PROJECT = "LANGSMITH_PROJECT"
LANGSMITH_TRACING = "LANGSMITH_TRACING"
LANGSMITH_PROJECT_URL = "LANGSMITH_PROJECT_URL"
LANGCHAIN_CALLBACKS_BACKGROUND = "LANGCHAIN_CALLBACKS_BACKGROUND"
DEPLOYED_EVENTS_ANALYST = "remote"
DEFAULT_LANGSMITH_PROJECT = "26E4_3"
DEFAULT_SLO_PROFILE = "production"
ACCESS_LOG_FORMAT = dumps(
    {
        "requestId": "$context.requestId",
        "ip": "$context.identity.sourceIp",
        "requestTime": "$context.requestTime",
        "routeKey": "$context.routeKey",
        "status": "$context.status",
        "integrationError": "$context.integrationErrorMessage",
    }
)
BASIC_EXECUTION_POLICY = (
    "Policy::arn:<AWS::Partition>:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
)


def bedrock_model_arns(model_id: str, *, partition: str, region: str, account: str) -> list[str]:
    """The resources InvokeModel must name to call model_id in region.

    A plain model id is one foundation model in region. A cross-region inference profile
    id (`us.`, `eu.`, ... prefix) is the profile in this account plus its foundation model
    in every region the profile may route to.
    """
    prefix = next((p for p in INFERENCE_PROFILE_PREFIXES if model_id.startswith(p)), None)
    if prefix is None:
        return [f"arn:{partition}:bedrock:{region}::foundation-model/{model_id}"]
    return [
        f"arn:{partition}:bedrock:{region}:{account}:inference-profile/{model_id}",
        f"arn:{partition}:bedrock:*::foundation-model/{model_id.removeprefix(prefix)}",
    ]


class AgentStack(Stack):
    """The incident responder's worker, api and analyst Lambdas with their doors and stores.

    Context values: `budget_email` (required), `ticks` (`off` disables the tick schedule),
    `model_ids` (JSON object of role to Bedrock model id, laid over the app config and
    passed as MODEL_IDS), `api_approvers` (JSON object of IAM ARN to approver actor, default
    `{}`), `slo_profile` (default production), `langsmith_tracing` (the string `true` turns
    tracing on), `langsmith_project` (default DEFAULT_LANGSMITH_PROJECT),
    `langsmith_project_url` (the project's page in the LangSmith UI, for trace links),
    `lwa_layer_arn` (default: the published
    Lambda Web Adapter arm64 layer, version LWA_LAYER_VERSION, in this stack's region) and
    `bundling=off` (ship bare sources, for tests). See the module docstring for the design.
    """

    def __init__(
        self, scope: Construct, construct_id: str, *, target: TargetStack, **kwargs: Any
    ) -> None:
        """Define the responder in scope, watching and remediating the orders target."""
        super().__init__(scope, construct_id, **kwargs)
        email = self.node.try_get_context("budget_email")
        if not email:
            raise ValueError("the AgentStack needs the context value budget_email")
        self._target = target
        self._bundling = self.node.try_get_context("bundling") != "off"
        model_ids = self._json_context("model_ids")
        config = names.app_config(
            {
                names.APP_CONFIG_PATH: str(APP_DIR / "config" / "app.yaml"),
                names.MODEL_IDS: model_ids or "",
            }
        )
        self._layer = LayerVersion.from_layer_version_arn(
            self,
            "WebAdapter",
            self.node.try_get_context("lwa_layer_arn")
            or f"arn:aws:lambda:{self.region}:{LWA_ACCOUNT}:layer:"
            f"LambdaAdapterLayerArm64:{LWA_LAYER_VERSION}",
        )

        self._stores()
        self._queues()
        self._secrets()
        shared = self._shared_environment(model_ids)

        self.analyst = self._function(
            "Analyst",
            ANALYST,
            "run.sh",
            ANALYST_TIMEOUT_SECONDS,
            {
                **{k: shared[k] for k in self._world_variables(model_ids)},
                **self._adapter_environment("buffered"),
            },
            layers=True,
        )
        self.analyst_url = self.analyst.add_function_url(
            auth_type=FunctionUrlAuthType.AWS_IAM, invoke_mode=InvokeMode.BUFFERED
        )
        self._grant_events(self.analyst)
        self._grant_models(self.analyst, [config.models[ANALYST_ROLE]])

        shared[names.EVENTS_ANALYST_URL] = self.analyst_url.url
        self.worker = self._function(
            "Worker",
            WORKER,
            "incident_responder.aws.worker.handler",
            WORKER_TIMEOUT_SECONDS,
            shared,
        )
        self.worker.add_event_source(
            SqsEventSource(
                self.queue,
                batch_size=WORKER_BATCH_SIZE,
                max_concurrency=WORKER_MAX_CONCURRENCY,
                report_batch_item_failures=True,
            )
        )
        self.queue.grant(self.worker, "sqs:ChangeMessageVisibility")
        self.api = self._function(
            "Api",
            API,
            "run.sh",
            WORKER_TIMEOUT_SECONDS,
            {
                **shared,
                APPROVERS_ENV: self._json_context("api_approvers") or "{}",
                **self._adapter_environment("response_stream"),
            },
            layers=True,
        )
        self.api_url = self.api.add_function_url(
            auth_type=FunctionUrlAuthType.AWS_IAM, invoke_mode=InvokeMode.RESPONSE_STREAM
        )
        models = sorted({*config.models.values(), EMBEDDING_MODEL_ID})
        for function in (self.worker, self.api):
            self._grant_inline_system(function, models)

        self._burn_alarms()
        self._ticks()
        webhook = self._telegram()
        self._budget(email)
        self._dead_letter_alarm()
        self._outputs(webhook)
        self._suppress_findings()

    def _json_context(self, key: str) -> str | None:
        """A JSON object context value as JSON text, whether given as text or as an object."""
        value = self.node.try_get_context(key)
        if value is None or isinstance(value, str):
            return value or None
        return dumps(value)

    def _stores(self) -> None:
        """The four agent tables, mirroring create_tables, and the checkpoint offload bucket."""
        string, number = AttributeType.STRING, AttributeType.NUMBER
        ledger = self._table("Ledger", ("pk", string), ("sk", number))
        ledger.add_global_secondary_index(
            index_name="recency",
            partition_key=Attribute(name="recency_pk", type=string),
            sort_key=Attribute(name="recency", type=number),
            projection_type=ProjectionType.KEYS_ONLY,
        )
        ledger.add_global_secondary_index(
            index_name="open",
            partition_key=Attribute(name="open_pk", type=string),
            sort_key=Attribute(name="recency", type=number),
            projection_type=ProjectionType.KEYS_ONLY,
        )
        self.tables = {
            names.LEDGER_TABLE: ledger,
            names.LEASES_TABLE: self._table("Leases", ("pk", string)),
            names.KNOWLEDGE_TABLE: self._table("Knowledge", ("pk", string), ("sk", string)),
            names.CHECKPOINTS_TABLE: self._table("Checkpoints", ("PK", string), ("SK", string)),
        }
        self.bucket = Bucket(
            self,
            "CheckpointOffload",
            block_public_access=BlockPublicAccess.BLOCK_ALL,
            encryption=BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

    def _table(
        self,
        construct_id: str,
        partition: tuple[str, AttributeType],
        sort: tuple[str, AttributeType] | None = None,
    ) -> Table:
        """An on-demand table with the given keys, destroyed with the stack."""
        return Table(
            self,
            construct_id,
            partition_key=Attribute(name=partition[0], type=partition[1]),
            sort_key=Attribute(name=sort[0], type=sort[1]) if sort is not None else None,
            billing_mode=BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )

    def _queues(self) -> None:
        """The work queue and its dead-letter queue, SSE-SQS encrypted and TLS only."""
        self.dead_letters = Queue(
            self,
            "DeadLetters",
            retention_period=Duration.days(14),
            encryption=QueueEncryption.SQS_MANAGED,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.DESTROY,
        )
        self.queue = Queue(
            self,
            "Work",
            visibility_timeout=Duration.seconds(QUEUE_VISIBILITY_SECONDS),
            encryption=QueueEncryption.SQS_MANAGED,
            enforce_ssl=True,
            dead_letter_queue=DeadLetterQueue(
                max_receive_count=MAX_RECEIVE_COUNT, queue=self.dead_letters
            ),
            removal_policy=RemovalPolicy.DESTROY,
        )

    def _dead_letter_alarm(self) -> None:
        """An alarm on any record left in the dead-letter queue, shown on the agent dashboard.

        It carries no actions, like the SLO alarms: its state shows on the dashboard and in
        the console, and the runbook says what to do when it fires.
        """
        depth = self.dead_letters.metric_approximate_number_of_messages_visible(
            period=Duration.minutes(5), statistic=Stats.MAXIMUM
        )
        alarm = Alarm(
            self,
            "DeadLetterDepth",
            alarm_name=DEAD_LETTER_ALARM,
            alarm_description="Records gave up after three receives and wait in the DLQ",
            metric=depth,
            threshold=1,
            comparison_operator=ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
            evaluation_periods=1,
            datapoints_to_alarm=1,
            treat_missing_data=TreatMissingData.NOT_BREACHING,
        )
        self.dashboard = Dashboard(self, "Dashboard", dashboard_name=DASHBOARD_NAME)
        self.dashboard.add_widgets(
            AlarmStatusWidget(title="Dead letters", alarms=[alarm], width=8, height=6),
            GraphWidget(
                title="Dead letters visible",
                left=[depth],
                left_annotations=[HorizontalAnnotation(value=1, label="alarm")],
                width=16,
                height=6,
            ),
        )

    def _secrets(self) -> None:
        """The Telegram and LangSmith secrets, holding placeholders until put out of band."""
        self.telegram_secret = Secret(
            self,
            "TelegramSecret",
            description="Telegram bot JSON {token, secret, chats}; value put out of band",
            secret_string_value=SecretValue.unsafe_plain_text(TELEGRAM_PLACEHOLDER),
            removal_policy=RemovalPolicy.DESTROY,
        )
        self.langsmith_secret = Secret(
            self,
            "LangSmithSecret",
            description="LangSmith API key; value put out of band",
            secret_string_value=SecretValue.unsafe_plain_text(LANGSMITH_PLACEHOLDER),
            removal_policy=RemovalPolicy.DESTROY,
        )

    def _world_variables(self, model_ids: str | None) -> list[str]:
        """The variables that locate the orders World, the SLOs and the model ids."""
        located = [
            names.SLOS_PATH,
            names.SLO_PROFILE,
            names.APP_CONFIG_PATH,
            names.ORDERS_LOG_GROUP,
            names.ORDERS_FUNCTION,
            names.ORDERS_ALIAS,
            names.FLAGS_PARAMETER,
        ]
        return [*located, names.MODEL_IDS] if model_ids else located

    def _shared_environment(self, model_ids: str | None) -> dict[str, str]:
        """The environment the worker and the api share (P4-R19).

        The deployed responder reaches the events analyst remotely (P5-R25) through
        EVENTS_ANALYST, while app.yaml keeps the in-process default for offline runs. Tracing
        adds LANGSMITH_TRACING and LANGCHAIN_CALLBACKS_BACKGROUND=false, so callbacks finish
        inside the invocation, and `langsmith_project_url` adds LANGSMITH_PROJECT_URL, the
        project page trace links are built from.
        """
        target = self._target
        environment = {
            **{variable: table.table_name for variable, table in self.tables.items()},
            names.CHECKPOINT_BUCKET: self.bucket.bucket_name,
            names.SLOS_PATH: config_path("slos.yaml"),
            names.SLO_PROFILE: self.node.try_get_context("slo_profile") or DEFAULT_SLO_PROFILE,
            names.APP_CONFIG_PATH: config_path("app.yaml"),
            names.ORDERS_LOG_GROUP: target.log_group.log_group_name,
            names.ORDERS_FUNCTION: target.function.function_name,
            names.ORDERS_ALIAS: target.alias.alias_name,
            names.FLAGS_PARAMETER: target.flags_parameter.parameter_name,
            names.TELEGRAM_SECRET_ARN: self.telegram_secret.secret_arn,
            LANGSMITH_SECRET_ARN: self.langsmith_secret.secret_arn,
            LANGSMITH_PROJECT: self.node.try_get_context("langsmith_project")
            or DEFAULT_LANGSMITH_PROJECT,
            names.EVENTS_ANALYST: DEPLOYED_EVENTS_ANALYST,
        }
        if self.node.try_get_context("langsmith_tracing") == "true":
            environment[LANGSMITH_TRACING] = "true"
            environment[LANGCHAIN_CALLBACKS_BACKGROUND] = "false"
        project_url = self.node.try_get_context("langsmith_project_url")
        if project_url:
            environment[LANGSMITH_PROJECT_URL] = project_url
        if model_ids:
            environment[names.MODEL_IDS] = model_ids
        return environment

    def _adapter_environment(self, invoke_mode: str) -> dict[str, str]:
        """The Lambda Web Adapter settings of an HTTP entry."""
        return {
            "AWS_LAMBDA_EXEC_WRAPPER": "/opt/bootstrap",
            "AWS_LWA_INVOKE_MODE": invoke_mode,
            "AWS_LWA_PORT": LWA_PORT,
        }

    def _function(
        self,
        construct_id: str,
        entry: AgentEntry,
        handler: str,
        timeout: int,
        environment: dict[str, str],
        *,
        layers: bool = False,
    ) -> Function:
        """A Python 3.13 arm64 function for entry with a one-week log group."""
        log_group = LogGroup(
            self,
            f"{construct_id}Logs",
            retention=RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        return Function(
            self,
            construct_id,
            runtime=Runtime.PYTHON_3_13,
            architecture=Architecture.ARM_64,
            handler=handler,
            code=agent_code(entry, self._bundling),
            memory_size=MEMORY_MB,
            timeout=Duration.seconds(timeout),
            log_group=log_group,
            layers=[self._layer] if layers else None,
            environment=environment,
        )

    def _grant_inline_system(self, function: Function, models: list[str]) -> None:
        """What a function running the whole system inline may do (worker and api alike)."""
        for table in self.tables.values():
            table.grant_read_write_data(function)
        function.add_to_role_policy(
            PolicyStatement(
                actions=["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                resources=[self.bucket.arn_for_objects("*")],
            )
        )
        self.telegram_secret.grant_read(function)
        self.langsmith_secret.grant_read(function)
        self._grant_world(function)
        self._grant_models(function, models)
        self._grant_analyst_url(function)

    def _grant_world(self, grantee: IGrantable) -> None:
        """The whole orders service surface the World adapter uses, effects included."""
        target = self._target
        statements = [
            PolicyStatement(
                actions=[
                    "lambda:GetAlias",
                    "lambda:ListVersionsByFunction",
                    "lambda:UpdateAlias",
                    "lambda:PutFunctionConcurrency",
                ],
                resources=[target.function.function_arn],
            ),
            PolicyStatement(
                actions=["ssm:GetParameter", "ssm:PutParameter"],
                resources=[target.flags_parameter.parameter_arn],
            ),
            PolicyStatement(
                actions=["logs:StartQuery"], resources=[target.log_group.log_group_arn]
            ),
            PolicyStatement(
                actions=["logs:GetQueryResults", "logs:StopQuery", "cloudwatch:GetMetricData"],
                resources=["*"],
            ),
        ]
        for statement in statements:
            grantee.grant_principal.add_to_principal_policy(statement)

    def _grant_events(self, grantee: IGrantable) -> None:
        """Logs Insights on the orders log group only: what the events analyst's queries use."""
        statements = [
            PolicyStatement(
                actions=["logs:StartQuery"], resources=[self._target.log_group.log_group_arn]
            ),
            PolicyStatement(actions=["logs:GetQueryResults", "logs:StopQuery"], resources=["*"]),
        ]
        for statement in statements:
            grantee.grant_principal.add_to_principal_policy(statement)

    def _grant_models(self, grantee: IGrantable, model_ids: list[str]) -> None:
        """Bedrock invocation (Converse and ConverseStream) of exactly model_ids."""
        resources = [
            arn
            for model_id in model_ids
            for arn in bedrock_model_arns(
                model_id, partition=self.partition, region=self.region, account=self.account
            )
        ]
        grantee.grant_principal.add_to_principal_policy(
            PolicyStatement(
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                resources=resources,
            )
        )

    def _grant_analyst_url(self, grantee: IGrantable) -> None:
        """Invocation of the analyst through its Function URL, and in no other way."""
        grantee.grant_principal.add_to_principal_policy(
            PolicyStatement(
                actions=["lambda:InvokeFunctionUrl"],
                resources=[self.analyst.function_arn],
                conditions={"StringEquals": {"lambda:FunctionUrlAuthType": "AWS_IAM"}},
            )
        )
        grantee.grant_principal.add_to_principal_policy(
            PolicyStatement(
                effect=Effect.ALLOW,
                actions=["lambda:InvokeFunction"],
                resources=[self.analyst.function_arn],
                conditions={"Bool": {"lambda:InvokedViaFunctionUrl": "true"}},
            )
        )

    def _burn_alarms(self) -> None:
        """The EventBridge rule sending composite burn alarms entering ALARM to the queue."""
        Rule(
            self,
            "BurnAlarms",
            event_pattern=EventPattern(
                source=[SOURCE],
                detail_type=[DETAIL_TYPE],
                detail={
                    "alarmName": [{"suffix": suffix} for suffix in BURN_SUFFIXES],
                    "state": {"value": ["ALARM"]},
                },
            ),
            targets=[SqsQueue(self.queue)],
        )

    def _ticks(self) -> None:
        """The one-minute tick schedule, enabled unless the context sets `ticks=off`."""
        Schedule(
            self,
            "Ticks",
            schedule=ScheduleExpression.rate(Duration.minutes(1)),
            target=SqsSendMessage(
                self.queue,
                input=ScheduleTargetInput.from_object({"kind": "tick"}),
                retry_attempts=0,
            ),
            enabled=self.node.try_get_context("ticks") != "off",
        )

    def _telegram(self) -> HttpApi:
        """The webhook API: POST /telegram sends the raw update to the queue, throttled."""
        attributes = {
            KIND_ATTRIBUTE: {"DataType": "String", "StringValue": TELEGRAM},
            SECRET_ATTRIBUTE: {
                "DataType": "String",
                "StringValue": "${request.header." + SECRET_HEADER + "}",
            },
            ENCODING_ATTRIBUTE: {"DataType": "String", "StringValue": BODY_ENCODING},
        }
        integration = HttpSqsIntegration(
            "TelegramToQueue",
            queue=self.queue,
            parameter_mapping=ParameterMapping()
            .custom("QueueUrl", self.queue.queue_url)
            .custom("MessageBody", "$request.body")
            .custom("MessageAttributes", dumps(attributes)),
        )
        api = HttpApi(self, "TelegramApi")
        self._webhook = api
        api.add_routes(path=TELEGRAM_PATH, methods=[HttpMethod.POST], integration=integration)
        access_logs = LogGroup(
            self,
            "TelegramAccessLogs",
            retention=RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        stage = api.default_stage.node.default_child
        stage.default_route_settings = CfnStage.RouteSettingsProperty(
            throttling_burst_limit=TELEGRAM_BURST, throttling_rate_limit=TELEGRAM_RATE
        )
        stage.access_log_settings = CfnStage.AccessLogSettingsProperty(
            destination_arn=access_logs.log_group_arn, format=ACCESS_LOG_FORMAT
        )
        return api

    def _budget(self, email: str) -> None:
        """The monthly USD 30 cost budget alerting email on actual spend past 10 and 25."""
        CfnBudget(
            self,
            "MonthlyBudget",
            budget=CfnBudget.BudgetDataProperty(
                budget_type="COST",
                time_unit="MONTHLY",
                budget_limit=CfnBudget.SpendProperty(amount=BUDGET_LIMIT_USD, unit="USD"),
            ),
            notifications_with_subscribers=[
                CfnBudget.NotificationWithSubscribersProperty(
                    notification=CfnBudget.NotificationProperty(
                        notification_type="ACTUAL",
                        comparison_operator="GREATER_THAN",
                        threshold=threshold,
                        threshold_type="ABSOLUTE_VALUE",
                    ),
                    subscribers=[
                        CfnBudget.SubscriberProperty(subscription_type="EMAIL", address=email)
                    ],
                )
                for threshold in BUDGET_ALERTS_USD
            ],
        )

    def _outputs(self, webhook: HttpApi) -> None:
        """The values the runbook's commands need."""
        outputs = {
            "ApiUrl": self.api_url.url,
            "ApiFunctionArn": self.api.function_arn,
            "AnalystUrl": self.analyst_url.url,
            "TelegramWebhookUrl": f"{webhook.api_endpoint}{TELEGRAM_PATH}",
            "TelegramSecretArn": self.telegram_secret.secret_arn,
            "LangSmithSecretArn": self.langsmith_secret.secret_arn,
            "KnowledgeTable": self.tables[names.KNOWLEDGE_TABLE].table_name,
            "QueueUrl": self.queue.queue_url,
            "DeadLetterQueueUrl": self.dead_letters.queue_url,
            "DeadLetterQueueArn": self.dead_letters.queue_arn,
            "WorkerLogGroup": self.worker.log_group.log_group_name,
        }
        for name, value in outputs.items():
            CfnOutput(self, name, value=value)

    def _suppress_findings(self) -> None:
        """Record the deliberate cdk-nag findings of this stack, each with its reason."""
        for table in self.tables.values():
            NagSuppressions.add_resource_suppressions(
                table,
                [
                    NagPackSuppression(
                        id="AwsSolutions-DDB3",
                        reason="Point-in-time recovery bills per GB-month; these demo tables "
                        "are destroyed with the stack at teardown, so a backup would outlive "
                        "nothing worth restoring.",
                    )
                ],
            )
        NagSuppressions.add_resource_suppressions(
            self.bucket,
            [
                NagPackSuppression(
                    id="AwsSolutions-S1",
                    reason="The bucket only holds checkpoints too large for a DynamoDB item; "
                    "access logs would need a second bucket and every request is already "
                    "made by the worker or api roles.",
                )
            ],
        )
        for secret in (self.telegram_secret, self.langsmith_secret):
            NagSuppressions.add_resource_suppressions(
                secret,
                [
                    NagPackSuppression(
                        id="AwsSolutions-SMG4",
                        reason="The Telegram bot token and LangSmith key are issued by third "
                        "parties with no rotation API; they are rotated by hand as the runbook "
                        "describes.",
                    )
                ],
            )
        NagSuppressions.add_resource_suppressions(
            self._webhook,
            [
                NagPackSuppression(
                    id="AwsSolutions-APIG4",
                    reason="Telegram cannot sign webhook calls; each update carries the "
                    "secret token header, which the worker verifies before any effect, so an "
                    "authorizer Lambda would repeat that check at extra cost.",
                )
            ],
            apply_to_children=True,
        )
        for function in (self.worker, self.api, self.analyst):
            NagSuppressions.add_resource_suppressions(
                function,
                [
                    NagPackSuppression(
                        id="AwsSolutions-L1",
                        reason="Python 3.13 is the pinned runtime of the whole project "
                        "(bundles are locked for it); a newer runtime is a deliberate upgrade.",
                    )
                ],
            )
            NagSuppressions.add_resource_suppressions(
                function.role,
                [
                    NagPackSuppression(
                        id="AwsSolutions-IAM4",
                        reason="The AWS managed AWSLambdaBasicExecutionRole only writes to "
                        "CloudWatch Logs, into the function log group this stack creates.",
                        applies_to=[BASIC_EXECUTION_POLICY],
                    ),
                    NagPackSuppression(
                        id="AwsSolutions-IAM5",
                        reason="Logs Insights GetQueryResults/StopQuery and CloudWatch "
                        "GetMetricData support no resource scoping; the recency and open "
                        "indexes of the ledger table, checkpoint objects of the stack bucket and "
                        "the foundation models a cross-region inference profile routes to are "
                        "named as narrowly as their ARNs allow.",
                        applies_to=[
                            "Resource::*",
                            RegexAppliesTo(
                                regex="/^Resource::<Ledger[0-9A-F]+\\.Arn>\\/index\\/\\*$/"
                            ),
                            RegexAppliesTo(
                                regex="/^Resource::<CheckpointOffload[0-9A-F]+\\.Arn>\\/\\*$/"
                            ),
                            RegexAppliesTo(
                                regex="/^Resource::arn:<AWS::Partition>:bedrock:\\*::"
                                "foundation-model\\/.+$/"
                            ),
                        ],
                    ),
                ],
                apply_to_children=True,
            )
