from json import dumps

import pytest
from aws_cdk import App, Environment
from aws_cdk.assertions import Template
from incident_responder.config import load_slos
from infra.slo import SloStack, burn_expression

from infra.app import SLOS_FILE

SLO_FILE = load_slos(SLOS_FILE, profile="production")
WINDOWS = {"1h": (3600, 14.4), "5m": (300, 14.4), "6h": (21600, 6), "30m": (1800, 6)}
COMPOSITES = {"fast-burn": ("1h", "5m"), "slow-burn": ("6h", "30m")}


@pytest.fixture(scope="module")
def stack() -> SloStack:
    return SloStack(App(), "OrdersSlo", slos=SLO_FILE, env=Environment(region="us-east-1"))


@pytest.fixture(scope="module")
def template(stack: SloStack) -> Template:
    return Template.from_stack(stack)


def _alarms(template: Template) -> dict[str, dict]:
    return {
        resource["Properties"]["AlarmName"]: resource["Properties"]
        for resource in template.find_resources("AWS::CloudWatch::Alarm").values()
    }


def _logical_ids(template: Template, resource_type: str) -> dict[str, str]:
    return {
        resource["Properties"]["AlarmName"]: logical_id
        for logical_id, resource in template.find_resources(resource_type).items()
    }


def test_burn_expression_is_error_rate_over_budget_guarded_for_empty_periods() -> None:
    assert burn_expression("1h", 0.999) == (
        "IF(total_1h > 0, (1 - good_1h/total_1h) / (1 - 0.999), 0)"
    )


def test_four_window_alarms_and_two_composites_per_slo(template: Template) -> None:
    template.resource_count_is("AWS::CloudWatch::Alarm", 8)
    template.resource_count_is("AWS::CloudWatch::CompositeAlarm", 4)
    names = {slo.name for slo in SLO_FILE.slos}
    assert set(_alarms(template)) == {f"{n}-burn-{w}" for n in names for w in WINDOWS}
    assert set(_logical_ids(template, "AWS::CloudWatch::CompositeAlarm")) == {
        f"{n}-{c}" for n in names for c in COMPOSITES
    }


@pytest.mark.parametrize("slo", SLO_FILE.slos, ids=lambda slo: slo.name)
@pytest.mark.parametrize("window", WINDOWS)
def test_window_alarm_computes_burn_over_its_window(template: Template, slo, window) -> None:
    period, threshold = WINDOWS[window]
    alarm = _alarms(template)[f"{slo.name}-burn-{window}"]
    assert alarm["Threshold"] == threshold
    assert alarm["ComparisonOperator"] == "GreaterThanOrEqualToThreshold"
    assert alarm["EvaluationPeriods"] == 1
    assert alarm["DatapointsToAlarm"] == 1
    assert alarm["TreatMissingData"] == "notBreaching"
    assert "AlarmActions" not in alarm
    queries = {query["Id"]: query for query in alarm["Metrics"]}
    expressions = [query for query in queries.values() if "Expression" in query]
    assert len(expressions) == 1
    assert expressions[0]["Expression"] == burn_expression(window, slo.target)
    assert expressions[0]["ReturnData"] is True
    for metric_id, metric_name in (
        (f"good_{window}", "GoodEvents"),
        (f"total_{window}", "TotalEvents"),
    ):
        stat = queries[metric_id]["MetricStat"]
        assert queries[metric_id]["ReturnData"] is False
        assert stat["Metric"] == {
            "Namespace": "Orders/SLI",
            "MetricName": metric_name,
            "Dimensions": [{"Name": "Slo", "Value": slo.name}],
        }
        assert stat["Period"] == period
        assert stat["Stat"] == "Sum"


def test_availability_burn_divides_by_its_error_budget(template: Template) -> None:
    alarm = _alarms(template)["checkout-availability-burn-1h"]
    expression = next(query for query in alarm["Metrics"] if "Expression" in query)
    assert "(1 - good_1h/total_1h) / (1 - 0.999)" in expression["Expression"]


@pytest.mark.parametrize("slo", SLO_FILE.slos, ids=lambda slo: slo.name)
@pytest.mark.parametrize("composite", COMPOSITES)
def test_composite_requires_both_windows_in_alarm(
    template: Template, stack: SloStack, slo, composite
) -> None:
    alarms = _logical_ids(template, "AWS::CloudWatch::Alarm")
    composites = template.find_resources("AWS::CloudWatch::CompositeAlarm")
    props = next(
        resource["Properties"]
        for resource in composites.values()
        if resource["Properties"]["AlarmName"] == f"{slo.name}-{composite}"
    )
    rule = dumps(props["AlarmRule"])
    assert "AlarmActions" not in props
    assert rule.count('ALARM(\\"') == 2
    assert " AND " in rule and " OR " not in rule
    for window in COMPOSITES[composite]:
        assert alarms[f"{slo.name}-burn-{window}"] in rule
    others = set(WINDOWS) - set(COMPOSITES[composite])
    for window in others:
        assert alarms[f"{slo.name}-burn-{window}"] not in rule


def test_dashboard_graphs_burn_and_explains_budget_per_slo(template: Template) -> None:
    dashboards = template.find_resources("AWS::CloudWatch::Dashboard")
    assert len(dashboards) == 1
    props = next(iter(dashboards.values()))["Properties"]
    assert props["DashboardName"] == "orders-slo"
    body = dumps(props["DashboardBody"])
    for slo in SLO_FILE.slos:
        for window in WINDOWS:
            assert burn_expression(window, slo.target) in body
        assert f"{slo.target * 100:g}% of requests to {slo.endpoint}" in body
    assert body.count('\\"value\\":14.4') == len(SLO_FILE.slos)
    assert body.count('\\"value\\":6') == len(SLO_FILE.slos)
    assert body.count('\\"type\\":\\"text\\"') == len(SLO_FILE.slos)
    assert "30 days" in body
