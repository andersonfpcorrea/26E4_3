"""Multiwindow, multi-burn-rate alerting and the burn dashboard for the orders SLOs.

The service publishes `GoodEvents` and `TotalEvents` per SLO under the `Orders/SLI`
namespace with the single dimension `Slo` (the SLO name). The burn rate of a window is
`(1 - good/total) / (1 - target)`: how many times faster than allowed the error budget is
being spent. Each SLO gets four window alarms and two composite alarms:

- `<slo>-fast-burn`: `<slo>-burn-1h` AND `<slo>-burn-5m`, both at burn >= 14.4
- `<slo>-slow-burn`: `<slo>-burn-6h` AND `<slo>-burn-30m`, both at burn >= 6

The alarms carry no actions: CloudWatch publishes every alarm state change to the default
EventBridge bus, which the agent ingress will match with the pattern

    {
      "source": ["aws.cloudwatch"],
      "detail-type": ["CloudWatch Alarm State Change"],
      "detail": {
        "alarmName": [{"suffix": "-fast-burn"}, {"suffix": "-slow-burn"}],
        "state": {"value": ["ALARM"]}
      }
    }

and map back to the SLO by stripping the suffix from the alarm name.
"""

from dataclasses import dataclass
from typing import Any

from aws_cdk import Duration, Stack
from aws_cdk.aws_cloudwatch import (
    Alarm,
    AlarmRule,
    AlarmState,
    ComparisonOperator,
    CompositeAlarm,
    Dashboard,
    GraphWidget,
    HorizontalAnnotation,
    MathExpression,
    Metric,
    TextWidget,
    TreatMissingData,
)
from constructs import Construct
from incident_responder.config import SloFile, SloSpec

NAMESPACE = "Orders/SLI"
DIMENSION = "Slo"
GOOD_METRIC = "GoodEvents"
TOTAL_METRIC = "TotalEvents"
DASHBOARD_NAME = "orders-slo"


@dataclass(frozen=True)
class BurnAlert:
    """A burn alert: a long and a short window that must both burn at least threshold."""

    suffix: str
    threshold: float
    windows: tuple[tuple[str, Duration], tuple[str, Duration]]


BURN_ALERTS = (
    BurnAlert("fast-burn", 14.4, (("1h", Duration.hours(1)), ("5m", Duration.minutes(5)))),
    BurnAlert("slow-burn", 6, (("6h", Duration.hours(6)), ("30m", Duration.minutes(30)))),
)


def burn_expression(window_label: str, target: float) -> str:
    """The metric math burn rate of one window over the ids `good_<label>` and `total_<label>`.

    Periods without traffic burn 0 instead of failing on a division by zero. The ids carry
    the window label so the four windows of an SLO can share one graph.
    """
    good, total = f"good_{window_label}", f"total_{window_label}"
    return f"IF({total} > 0, (1 - {good}/{total}) / (1 - {target}), 0)"


def burn_rate(slo: SloSpec, window_label: str, period: Duration) -> MathExpression:
    """The burn rate of slo summed over period, labelled with the window."""
    return MathExpression(
        expression=burn_expression(window_label, slo.target),
        using_metrics={
            f"good_{window_label}": _sli_metric(slo, GOOD_METRIC, period),
            f"total_{window_label}": _sli_metric(slo, TOTAL_METRIC, period),
        },
        period=period,
        label=f"burn {window_label}",
    )


def _sli_metric(slo: SloSpec, metric_name: str, period: Duration) -> Metric:
    """One of the service's SLI counters for slo, summed over period."""
    return Metric(
        namespace=NAMESPACE,
        metric_name=metric_name,
        dimensions_map={DIMENSION: slo.name},
        statistic="Sum",
        period=period,
    )


def _percent(fraction: float) -> str:
    """fraction as a short percentage, such as 99.9%."""
    return f"{fraction * 100:g}%"


def _window(hours: float) -> str:
    """A window length in whole days when it is one, otherwise in hours."""
    if hours % 24 == 0:
        return f"{hours / 24:g} days"
    return f"{hours:g} hours"


def budget_text(slo: SloSpec) -> str:
    """Markdown stating what slo promises, its target, window and error budget."""
    if slo.kind == "latency":
        objective = f"requests to {slo.endpoint} complete within {slo.threshold_ms} ms"
    else:
        objective = f"requests to {slo.endpoint} succeed without a 5xx"
    alerts = "; ".join(
        f"{alert.suffix}: burn >= {alert.threshold:g} over "
        + " and ".join(label for label, _ in alert.windows)
        for alert in BURN_ALERTS
    )
    return (
        f"### {slo.name}\n"
        f"{_percent(slo.target)} of {objective} over {_window(slo.window_hours)}. "
        f"Error budget: {_percent(1 - slo.target)} of requests.\n\n"
        f"Alerts - {alerts}."
    )


class SloStack(Stack):
    """Burn-rate alarms and the `orders-slo` dashboard for every SLO of an SLO file.

    Alarm names are physical and deterministic (`<slo>-burn-<window>`, `<slo>-fast-burn`,
    `<slo>-slow-burn`) so alarm events map back to their SLO; see the module docstring for
    the EventBridge pattern. Missing data never breaches, so a quiet service stays OK.
    """

    def __init__(
        self, scope: Construct, construct_id: str, *, slos: SloFile, **kwargs: Any
    ) -> None:
        """Define the alarms and dashboard for slos in scope."""
        super().__init__(scope, construct_id, **kwargs)
        self.dashboard = Dashboard(self, "Dashboard", dashboard_name=DASHBOARD_NAME)
        for slo in slos.slos:
            self._add_slo(slo)

    def _add_slo(self, slo: SloSpec) -> None:
        """Add the window alarms, composites and dashboard row of one SLO."""
        rates = []
        for alert in BURN_ALERTS:
            alarms = []
            for label, period in alert.windows:
                rate = burn_rate(slo, label, period)
                rates.append(rate)
                alarms.append(self._window_alarm(slo, label, rate, alert.threshold))
            name = f"{slo.name}-{alert.suffix}"
            CompositeAlarm(
                self,
                name,
                composite_alarm_name=name,
                alarm_description=(
                    f"{slo.name} burns its error budget at >= {alert.threshold:g}x over "
                    + " and ".join(label for label, _ in alert.windows)
                ),
                alarm_rule=AlarmRule.all_of(
                    *(AlarmRule.from_alarm(alarm, AlarmState.ALARM) for alarm in alarms)
                ),
            )
        self.dashboard.add_widgets(
            TextWidget(markdown=budget_text(slo), width=8, height=6),
            GraphWidget(
                title=f"{slo.name} burn rate",
                left=rates,
                left_annotations=[
                    HorizontalAnnotation(value=alert.threshold, label=alert.suffix)
                    for alert in BURN_ALERTS
                ],
                width=16,
                height=6,
            ),
        )

    def _window_alarm(
        self, slo: SloSpec, label: str, rate: MathExpression, threshold: float
    ) -> Alarm:
        """One window alarm: rate at or above threshold in a single period."""
        name = f"{slo.name}-burn-{label}"
        return Alarm(
            self,
            name,
            alarm_name=name,
            alarm_description=f"{slo.name} burn rate over {label} >= {threshold:g}",
            metric=rate,
            threshold=threshold,
            comparison_operator=ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
            evaluation_periods=1,
            datapoints_to_alarm=1,
            treat_missing_data=TreatMissingData.NOT_BREACHING,
        )
