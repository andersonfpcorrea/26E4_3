from json import loads
from pathlib import Path
from runpy import run_path

import pytest
from aws_cdk.cx_api import CloudAssembly

from infra import app as app_module
from infra.app import build_app, context_from_args

ENTRY = Path(app_module.__file__).resolve().parents[2] / "app.py"

STACK_NAMES = {"OrdersTarget", "OrdersSlo", "OrdersLoad", "IncidentAgent"}


@pytest.fixture(scope="module")
def assembly(tmp_path_factory: pytest.TempPathFactory) -> CloudAssembly:
    outdir = tmp_path_factory.mktemp("cdk-out")
    return build_app(
        str(outdir), context={"bundling": "off", "budget_email": "ops@example.com"}
    ).synth()


def test_app_defines_four_stacks(assembly: CloudAssembly) -> None:
    assert {stack.stack_name for stack in assembly.stacks} == STACK_NAMES


def test_synth_produces_templates(assembly: CloudAssembly) -> None:
    for name in STACK_NAMES:
        assert (Path(assembly.directory) / f"{name}.template.json").is_file()


def test_slo_stack_alarms_on_the_production_slos(assembly: CloudAssembly) -> None:
    template = loads((Path(assembly.directory) / "OrdersSlo.template.json").read_text())
    names = {
        resource["Properties"]["AlarmName"]
        for resource in template["Resources"].values()
        if resource["Type"] == "AWS::CloudWatch::CompositeAlarm"
    }
    assert names == {
        f"{slo}-{speed}"
        for slo in ("checkout-availability", "checkout-latency")
        for speed in ("fast-burn", "slow-burn")
    }


def test_agent_deploys_after_the_target_it_watches(assembly: CloudAssembly) -> None:
    agent = assembly.get_stack_by_name("IncidentAgent")
    assert "OrdersTarget" in {dependency.id for dependency in agent.dependencies}


def test_context_from_args_reads_cdk_style_pairs() -> None:
    argv = ["-c", "budget_email=a@b.c", "-c", 'api_approvers={"arn": "on-call"}', "-c", "x=1=2"]
    assert context_from_args(argv) == {
        "budget_email": "a@b.c",
        "api_approvers": '{"arn": "on-call"}',
        "x": "1=2",
    }


@pytest.mark.parametrize("argv", [["-c"], ["-c", "novalue"], ["budget_email=a@b.c"]])
def test_context_from_args_rejects_malformed_pairs(argv: list[str]) -> None:
    with pytest.raises(ValueError, match="-c key=value"):
        context_from_args(argv)


def test_the_entry_passes_cdk_style_arguments_through_to_synth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def redirected(outdir: str | None = None, context: dict[str, str] | None = None):
        seen["outdir"], seen["context"] = outdir, context
        return build_app(str(tmp_path), context)

    monkeypatch.setattr(app_module, "build_app", redirected)
    monkeypatch.setattr(
        "sys.argv",
        [str(ENTRY), "-c", "bundling=off", "-c", "budget_email=ops@example.com", "-c", "ticks=off"],
    )
    run_path(str(ENTRY), run_name="__main__")
    assert seen["outdir"] == str(ENTRY.parent / "cdk.out")
    assert seen["context"] == {
        "bundling": "off",
        "budget_email": "ops@example.com",
        "ticks": "off",
    }
    template = loads((tmp_path / "IncidentAgent.template.json").read_text())
    schedules = [
        resource["Properties"]
        for resource in template["Resources"].values()
        if resource["Type"] == "AWS::Scheduler::Schedule"
    ]
    assert [schedule["State"] for schedule in schedules] == ["DISABLED"]
