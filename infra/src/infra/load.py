"""The load generator: a Lambda that sends synthetic traffic to the orders API each minute.

It is created disabled. Nothing runs until the schedule is enabled out of band (see the
Makefile targets `traffic-on` and `traffic-off`), so deploying the stack never starts
traffic or cost.
"""

from typing import Any

from aws_cdk import Duration, RemovalPolicy, Stack
from aws_cdk.aws_iam import Role, ServicePrincipal
from aws_cdk.aws_lambda import Architecture, Function, Runtime
from aws_cdk.aws_logs import LogGroup, RetentionDays
from aws_cdk.aws_scheduler import Schedule, ScheduleExpression
from aws_cdk.aws_scheduler_targets import LambdaInvoke
from cdk_nag import NagSuppressions
from constructs import Construct

from infra.target import TargetStack, service_code

HANDLER = "orders.load.lambda_handler"
RATE_PER_MINUTE = 120
SCHEDULE_NAME = "orders-load"


class LoadStack(Stack):
    """Traffic for the orders target: a Python 3.13 arm64 function and its disabled schedule.

    The function reuses the target's code asset (bundled service, or its bare source when
    the context flag `bundling=off` is set), reads the API endpoint from the target stack
    and sends RATE_PER_MINUTE requests per invocation with a 60 second timeout. An
    EventBridge Scheduler schedule `rate(1 minute)` invokes it through a dedicated role
    that may only invoke this function and does not retry a failed invocation; the
    function's async invoke config also retries 0 times and drops events older than 2
    minutes. Overlap between minutes is prevented by the load function's 40 second time
    budget under its 60 second timeout. The context key `load_reserved_concurrency`
    optionally caps the function's concurrent executions; it is unset by default so
    accounts with a 10 execution limit can deploy. The schedule is created DISABLED.
    """

    def __init__(
        self, scope: Construct, construct_id: str, *, target: TargetStack, **kwargs: Any
    ) -> None:
        """Define the load generator in scope against the API of target."""
        super().__init__(scope, construct_id, **kwargs)
        bundling = self.node.try_get_context("bundling") != "off"
        log_group = LogGroup(
            self,
            "LoadLogs",
            retention=RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        reserved = self.node.try_get_context("load_reserved_concurrency")
        self.function = Function(
            self,
            "LoadFunction",
            runtime=Runtime.PYTHON_3_13,
            architecture=Architecture.ARM_64,
            handler=HANDLER,
            code=service_code(bundling),
            memory_size=256,
            timeout=Duration.seconds(60),
            reserved_concurrent_executions=int(reserved) if reserved is not None else None,
            retry_attempts=0,
            max_event_age=Duration.minutes(2),
            log_group=log_group,
            environment={
                "API_URL": target.api_url.value,
                "RATE_PER_MINUTE": str(RATE_PER_MINUTE),
                "POWERTOOLS_SERVICE_NAME": "orders-load",
            },
        )
        self.scheduler_role = Role(
            self,
            "SchedulerRole",
            assumed_by=ServicePrincipal(
                "scheduler.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ),
        )
        self.function.grant_invoke(self.scheduler_role)
        self.schedule = Schedule(
            self,
            "EveryMinute",
            schedule_name=SCHEDULE_NAME,
            schedule=ScheduleExpression.rate(Duration.minutes(1)),
            target=LambdaInvoke(self.function, role=self.scheduler_role, retry_attempts=0),
            enabled=False,
        )
        NagSuppressions.add_resource_suppressions(
            self.function,
            [
                {
                    "id": "AwsSolutions-L1",
                    "reason": "Python 3.13 is the pinned runtime of the whole project "
                    "(bundled dependencies are locked for it); a newer runtime is a deliberate "
                    "upgrade, not a demo default.",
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
            self.scheduler_role,
            [
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": "grant_invoke also allows the function's version and alias "
                    "qualifiers (function ARN followed by :*); the role still invokes "
                    "only this one function.",
                    "applies_to": [{"regex": "/^Resource::<LoadFunction[0-9A-F]+\\.Arn>:\\*$/"}],
                }
            ],
            apply_to_children=True,
        )
