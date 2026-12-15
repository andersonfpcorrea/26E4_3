import pytest
from aws_cdk import App, Environment
from aws_cdk.assertions import Match, Template
from incident_responder.config import load_slos
from infra.load import LoadStack
from infra.target import TargetStack
from orders.load import TIME_BUDGET_SECONDS

from infra.app import SLOS_FILE

SLOS = load_slos(SLOS_FILE, profile="production").slos


@pytest.fixture(scope="module")
def template() -> Template:
    app = App(context={"bundling": "off"})
    env = Environment(region="us-east-1")
    target = TargetStack(app, "OrdersTarget", slos=SLOS, env=env)
    return Template.from_stack(LoadStack(app, "OrdersLoad", target=target, env=env))


def test_schedule_is_rate_one_minute_and_disabled(template: Template) -> None:
    template.resource_count_is("AWS::Scheduler::Schedule", 1)
    template.has_resource_properties(
        "AWS::Scheduler::Schedule",
        {"State": "DISABLED", "ScheduleExpression": "rate(1 minute)"},
    )


def test_function_config(template: Template) -> None:
    template.resource_count_is("AWS::Lambda::Function", 1)
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "Runtime": "python3.13",
            "Architectures": ["arm64"],
            "Handler": "orders.load.lambda_handler",
            "Timeout": 60,
            "Environment": {
                "Variables": Match.object_like(
                    {
                        "API_URL": Match.any_value(),
                        "RATE_PER_MINUTE": "120",
                        "POWERTOOLS_SERVICE_NAME": "orders-load",
                    }
                )
            },
        },
    )
    template.has_resource_properties("AWS::Logs::LogGroup", {"RetentionInDays": 7})


def test_api_url_comes_from_the_target_stack(template: Template) -> None:
    function = next(iter(template.find_resources("AWS::Lambda::Function").values()))
    api_url = function["Properties"]["Environment"]["Variables"]["API_URL"]
    assert "Fn::ImportValue" in api_url or "Fn::ImportValue" in str(api_url)


def test_scheduler_role_may_only_invoke_the_function(template: Template) -> None:
    roles = template.find_resources(
        "AWS::IAM::Role",
        {"Properties": {"AssumeRolePolicyDocument": Match.object_like({})}},
    )
    scheduler_roles = [
        role
        for role in roles.values()
        if "scheduler.amazonaws.com" in str(role["Properties"]["AssumeRolePolicyDocument"])
    ]
    assert len(scheduler_roles) == 1
    statements = [
        statement
        for policy in template.find_resources("AWS::IAM::Policy").values()
        if "SchedulerRole" in str(policy["Properties"]["Roles"])
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]
    ]
    assert statements
    assert {statement["Action"] for statement in statements} == {"lambda:InvokeFunction"}
    assert all(statement["Effect"] == "Allow" for statement in statements)


def test_schedule_targets_the_function_with_that_role(template: Template) -> None:
    template.has_resource_properties(
        "AWS::Scheduler::Schedule",
        {
            "Target": {
                "Arn": {"Fn::GetAtt": [Match.string_like_regexp("LoadFunction"), "Arn"]},
                "RoleArn": {"Fn::GetAtt": [Match.string_like_regexp("SchedulerRole"), "Arn"]},
            }
        },
    )


def test_concurrency_is_not_reserved_by_default(template: Template) -> None:
    function = next(iter(template.find_resources("AWS::Lambda::Function").values()))
    assert "ReservedConcurrentExecutions" not in function["Properties"]


def test_concurrency_is_reserved_from_context() -> None:
    app = App(context={"bundling": "off", "load_reserved_concurrency": "1"})
    env = Environment(region="us-east-1")
    target = TargetStack(app, "OrdersTarget", slos=SLOS, env=env)
    reserved = Template.from_stack(LoadStack(app, "OrdersLoad", target=target, env=env))
    reserved.has_resource_properties("AWS::Lambda::Function", {"ReservedConcurrentExecutions": 1})


def test_time_budget_is_under_the_function_timeout(template: Template) -> None:
    function = next(iter(template.find_resources("AWS::Lambda::Function").values()))
    assert TIME_BUDGET_SECONDS < function["Properties"]["Timeout"]


def test_async_invoke_does_not_retry_and_drops_stale_events(template: Template) -> None:
    template.has_resource_properties(
        "AWS::Lambda::EventInvokeConfig",
        {"MaximumRetryAttempts": 0, "MaximumEventAgeInSeconds": 120},
    )


def test_schedule_does_not_retry_failed_invocations(template: Template) -> None:
    template.has_resource_properties(
        "AWS::Scheduler::Schedule",
        {"Target": Match.object_like({"RetryPolicy": {"MaximumRetryAttempts": 0}})},
    )


def test_scheduler_role_trust_is_pinned_to_the_stack_account(template: Template) -> None:
    template.has_resource_properties(
        "AWS::IAM::Role",
        {
            "AssumeRolePolicyDocument": {
                "Statement": [
                    Match.object_like(
                        {
                            "Principal": {"Service": "scheduler.amazonaws.com"},
                            "Condition": {"StringEquals": {"aws:SourceAccount": Match.any_value()}},
                        }
                    )
                ]
            }
        },
    )
