from json import loads
from pathlib import Path

import pytest
from aws_cdk import App, Stack
from aws_cdk.assertions import Annotations, Match
from aws_cdk.cx_api import CloudAssembly

from infra.app import build_app

STACK_NAMES = ("OrdersTarget", "OrdersSlo", "OrdersLoad", "IncidentAgent")
MIN_REASON_LENGTH = 20
SUPPRESSED_RULES = {
    "OrdersTarget": {
        "AwsSolutions-DDB3",
        "AwsSolutions-L1",
        "AwsSolutions-IAM4",
        "AwsSolutions-APIG4",
    },
    "OrdersSlo": set(),
    "OrdersLoad": {"AwsSolutions-L1", "AwsSolutions-IAM4", "AwsSolutions-IAM5"},
    "IncidentAgent": {
        "AwsSolutions-DDB3",
        "AwsSolutions-L1",
        "AwsSolutions-IAM4",
        "AwsSolutions-IAM5",
        "AwsSolutions-S1",
        "AwsSolutions-SMG4",
        "AwsSolutions-APIG4",
    },
}


@pytest.fixture(scope="module")
def app(tmp_path_factory: pytest.TempPathFactory) -> App:
    outdir = tmp_path_factory.mktemp("cdk-out")
    built = build_app(str(outdir), context={"bundling": "off", "budget_email": "ops@example.com"})
    built.synth()
    return built


@pytest.fixture(scope="module")
def synthesized(app: App) -> tuple[Stack, ...]:
    return tuple(app.node.find_child(name) for name in STACK_NAMES)


@pytest.fixture(scope="module")
def assembly(app: App) -> CloudAssembly:
    return app.synth()


@pytest.mark.parametrize("name", STACK_NAMES)
def test_no_aws_solutions_errors(synthesized: tuple[Stack, ...], name: str) -> None:
    stack = next(stack for stack in synthesized if stack.node.id == name)
    findings = Annotations.from_stack(stack).find_error(
        "*", Match.string_like_regexp("AwsSolutions-.*")
    )
    assert [finding.entry.data for finding in findings] == []


@pytest.mark.parametrize("name", STACK_NAMES)
def test_no_aws_solutions_warnings(synthesized: tuple[Stack, ...], name: str) -> None:
    stack = next(stack for stack in synthesized if stack.node.id == name)
    findings = Annotations.from_stack(stack).find_warning(
        "*", Match.string_like_regexp("AwsSolutions-.*")
    )
    assert [finding.entry.data for finding in findings] == []


def test_every_suppression_has_a_specific_reason(assembly: CloudAssembly) -> None:
    suppressions = []
    for name in STACK_NAMES:
        template = loads((Path(assembly.directory) / f"{name}.template.json").read_text())
        for resource in template["Resources"].values():
            suppressions.extend(
                resource.get("Metadata", {}).get("cdk_nag", {}).get("rules_to_suppress", [])
            )
    assert suppressions
    assert all(len(item.get("reason", "")) >= MIN_REASON_LENGTH for item in suppressions)


@pytest.mark.parametrize("name", STACK_NAMES)
def test_suppressed_rules_are_exactly_the_reviewed_set(assembly: CloudAssembly, name: str) -> None:
    template = loads((Path(assembly.directory) / f"{name}.template.json").read_text())
    rules = {
        item["id"]
        for resource in template["Resources"].values()
        for item in resource.get("Metadata", {}).get("cdk_nag", {}).get("rules_to_suppress", [])
    }
    assert rules == SUPPRESSED_RULES[name]


def test_inference_profile_models_keep_the_agent_stack_clean(tmp_path: Path) -> None:
    context = {
        "bundling": "off",
        "budget_email": "ops@example.com",
        "model_ids": '{"commander": "us.amazon.nova-pro-v1:0"}',
    }
    built = build_app(str(tmp_path), context=context)
    built.synth()
    stack = built.node.find_child("IncidentAgent")
    annotations = Annotations.from_stack(stack)
    pattern = Match.string_like_regexp("AwsSolutions-.*")
    assert [f.entry.data for f in annotations.find_error("*", pattern)] == []
    assert [f.entry.data for f in annotations.find_warning("*", pattern)] == []
