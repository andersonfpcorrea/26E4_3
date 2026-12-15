"""The burn-alarm door of the deployed responder: EventBridge alarm events become incidents.

CloudWatch publishes every alarm state change to the default EventBridge bus. Only a
composite burn alarm of a known SLO entering ALARM opens an incident; every other event,
including malformed ones, maps to None so the caller can drop it without special cases.

The suffixes live here rather than being imported from `infra.slo`, which would pull the CDK
into the Lambda runtime; a test keeps the two in step.
"""

from collections.abc import Mapping
from typing import Any

from primitives.messages import Act, DataPart, Message, message_id, new_message

from incident_responder.config import SloFile

SOURCE = "aws.cloudwatch"
DETAIL_TYPE = "CloudWatch Alarm State Change"
BURN_SUFFIXES = ("-fast-burn", "-slow-burn")
SENDER = "cloudwatch"
RECIPIENT = "incident"


def alarm_to_message(event: Any, *, slos: SloFile) -> Message | None:
    """The request that opens the incident a burn alarm event reports, or None to ignore it.

    The event must come from `aws.cloudwatch` with detail-type `CloudWatch Alarm State
    Change`, enter the ALARM state, and name an alarm `<slo>-fast-burn` or `<slo>-slow-burn`
    for an SLO in slos. The task id `inc-<alarm name>-<state change time>` identifies the
    state change, so a redelivered event joins the same incident; the message id derives from
    the EventBridge event id, so a retried delivery of one event is accepted once.
    """
    if not isinstance(event, Mapping):
        return None
    if event.get("source") != SOURCE or event.get("detail-type") != DETAIL_TYPE:
        return None
    event_id = event.get("id")
    detail = event.get("detail")
    if not _text(event_id) or not isinstance(detail, Mapping):
        return None
    state = detail.get("state")
    alarm = detail.get("alarmName")
    if not isinstance(state, Mapping) or state.get("value") != "ALARM" or not _text(alarm):
        return None
    changed_at = state.get("timestamp")
    burn = _burn_of(slos, alarm)
    if burn is None or not _text(changed_at):
        return None
    slo, suffix = burn
    return new_message(
        id=message_id("eventbridge", event_id),
        task_id=f"inc-{alarm}-{changed_at}",
        sender=SENDER,
        recipient=RECIPIENT,
        act=Act.REQUEST,
        parts=(DataPart(data={"slo": slo, "alarm": alarm, "burn": suffix, "since": changed_at}),),
    )


def _burn_of(slos: SloFile, alarm: str) -> tuple[str, str] | None:
    """The SLO name and burn kind an alarm name stands for, None when it names neither."""
    known = {spec.name for spec in slos.slos}
    for suffix in BURN_SUFFIXES:
        slo = alarm.removesuffix(suffix)
        if slo != alarm and slo in known:
            return slo, suffix.removeprefix("-")
    return None


def _text(value: Any) -> bool:
    """Whether value is a non-empty string."""
    return isinstance(value, str) and value != ""
