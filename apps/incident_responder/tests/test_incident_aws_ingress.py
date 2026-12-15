from copy import deepcopy

import pytest
from incident_responder.aws.ingress import BURN_SUFFIXES, alarm_to_message
from infra.slo import BURN_ALERTS
from primitives.messages import Act, data_of, reserved_id

EVENT = {
    "version": "0",
    "id": "c4c1c1c9-6542-e61b-6ef0-8c4d36933a92",
    "detail-type": "CloudWatch Alarm State Change",
    "source": "aws.cloudwatch",
    "account": "123456789012",
    "time": "2026-12-01T10:00:05Z",
    "region": "us-east-1",
    "resources": [
        "arn:aws:cloudwatch:us-east-1:123456789012:alarm:checkout-availability-fast-burn"
    ],
    "detail": {
        "alarmName": "checkout-availability-fast-burn",
        "state": {
            "value": "ALARM",
            "reason": "composite rule matched",
            "timestamp": "2026-12-01T10:00:00.000+0000",
        },
        "previousState": {"value": "OK", "timestamp": "2026-12-01T09:00:00.000+0000"},
    },
}


def _event(**changes):
    event = deepcopy(EVENT)
    for path, value in changes.items():
        target = event
        *parents, last = path.split("__")
        for key in parents:
            target = target[key]
        if value is _DELETE:
            del target[last]
        else:
            target[last] = value
    return event


_DELETE = object()


def test_suffixes_match_the_infra_alarms():
    assert BURN_SUFFIXES == tuple(f"-{alert.suffix}" for alert in BURN_ALERTS)


def test_fast_burn_alarm_opens_an_incident_for_its_slo(slos):
    message = alarm_to_message(EVENT, slos=slos)

    assert message is not None
    assert message.task_id == "inc-checkout-availability-fast-burn-2026-12-01T10:00:00.000+0000"
    assert message.id == "eventbridge:c4c1c1c9-6542-e61b-6ef0-8c4d36933a92"
    assert not reserved_id(message.id)
    assert message.sender == "cloudwatch"
    assert message.recipient == "incident"
    assert message.act is Act.REQUEST
    assert data_of(message)["slo"] == "checkout-availability"
    assert data_of(message)["alarm"] == "checkout-availability-fast-burn"
    assert data_of(message)["burn"] == "fast-burn"


def test_slow_burn_alarm_maps_to_its_slo(slos):
    event = _event(detail__alarmName="checkout-latency-slow-burn")

    message = alarm_to_message(event, slos=slos)

    assert message is not None
    assert data_of(message)["slo"] == "checkout-latency"
    assert data_of(message)["burn"] == "slow-burn"
    assert message.task_id == "inc-checkout-latency-slow-burn-2026-12-01T10:00:00.000+0000"


def test_the_same_event_id_gives_the_same_message_id(slos):
    first = alarm_to_message(EVENT, slos=slos)
    second = alarm_to_message(deepcopy(EVENT), slos=slos)

    assert first is not None and second is not None
    assert first.id == second.id
    assert first == second


def test_another_event_for_the_same_state_change_joins_its_incident(slos):
    redelivered = _event(id="another-event-id")

    first = alarm_to_message(EVENT, slos=slos)
    second = alarm_to_message(redelivered, slos=slos)

    assert first is not None and second is not None
    assert first.task_id == second.task_id


def test_a_new_alarm_state_change_opens_a_new_incident(slos):
    realarm = _event(id="later-event-id", detail__state__timestamp="2026-12-01T12:30:00.000+0000")

    first = alarm_to_message(EVENT, slos=slos)
    second = alarm_to_message(realarm, slos=slos)

    assert first is not None and second is not None
    assert second.task_id == "inc-checkout-availability-fast-burn-2026-12-01T12:30:00.000+0000"
    assert second.task_id != first.task_id
    assert second.id != first.id


@pytest.mark.parametrize("state", ["OK", "INSUFFICIENT_DATA", "alarm", ""])
def test_non_alarm_states_are_ignored(slos, state):
    assert alarm_to_message(_event(detail__state__value=state), slos=slos) is None


@pytest.mark.parametrize("source", ["aws.ec2", "custom.cloudwatch", "", None])
def test_other_sources_are_ignored(slos, source):
    assert alarm_to_message(_event(source=source), slos=slos) is None


def test_other_detail_types_are_ignored(slos):
    event = deepcopy(EVENT)
    event["detail-type"] = "CloudWatch Alarm Configuration Change"

    assert alarm_to_message(event, slos=slos) is None


@pytest.mark.parametrize(
    "name",
    [
        "checkout-availability-burn-1h",
        "checkout-availability-fast-burn-extra",
        "checkout-availabilityfast-burn",
        "-fast-burn",
        "unknown-slo-fast-burn",
        "",
    ],
)
def test_other_alarm_names_are_ignored(slos, name):
    assert alarm_to_message(_event(detail__alarmName=name), slos=slos) is None


@pytest.mark.parametrize(
    "event",
    [
        {},
        {"source": "aws.cloudwatch"},
        _event(detail=_DELETE),
        _event(detail="not-a-mapping"),
        _event(detail__state=_DELETE),
        _event(detail__state__timestamp=_DELETE),
        _event(detail__state__timestamp=""),
        _event(detail__state__timestamp=12),
        _event(detail__alarmName=7),
        _event(id=_DELETE),
        _event(id=""),
        _event(id=3),
    ],
)
def test_malformed_events_are_ignored(slos, event):
    assert alarm_to_message(event, slos=slos) is None


def test_non_mapping_event_is_ignored(slos):
    assert alarm_to_message("not an event", slos=slos) is None
