"""The deployed responder's worker: one SQS queue carries the traffic of every door.

Burn alarms from EventBridge, Telegram webhook updates from API Gateway and the scheduler's
ticks all arrive as SQS records. `handler` is the Lambda entry point; it builds the Worker
once per container from the environment and hands it each batch. The Worker tells records
apart by the `kind` message attribute (alarm, telegram or tick); EventBridge cannot set
message attributes, so a record without one is an alarm when its body is an EventBridge
envelope and a tick when its body is `{"kind": "tick"}`. A record of no known kind, or one
whose body cannot be read, is poison: it is logged and dropped, since redelivering it would
never help. A record whose handling raises is reported in `batchItemFailures`, so SQS
redelivers it alone while the rest of the batch stands; its visibility is first shortened to
RETRY_DELAY seconds, so a failed page is retried in about a minute rather than after the
queue's long visibility timeout (P4-R27). Shortening is best effort: when it fails, the
failure is logged and the record waits out the queue's timeout. After three receives SQS
moves the record to the dead-letter queue.

What the runtime returns for delivery goes out through the Telegram port at most once: the
runtime claims every notification before handing it over, so a send that fails is logged
and never retried. Approval reminders and expiry bound what a lost request costs.

A burn alarm joins the incident its SLO's claim names when that incident is open, still
starting, or completed after the alarm fired or within the cool-down; after an incident that
failed, was canceled or rejected, or let an approval expire, it opens its own and pages. An
open incident stuck past the runtime's stale_after while working, or past the approval
expiry plus EXPIRY_MARGIN while waiting on an approval, is no longer joined either (P4-R26).
Claims are a compare-and-set through Ledger dedupe, so containers deciding at once agree on
one incident. Every run happens inline (P4-R2), so the runtime's lease lasts the
Lambda maximum of 900 s; the function timeout must not exceed it.

Operator commands never reach the runtime. `/status` answers with the open incidents and
`/autonomy <profile>` lets a bound human lower or raise the autonomy profile (P3-R10: only
humans may raise it). Containers keep the profile in memory, so every change, whether an
operator's or an agent's lowering, is recorded in the Ledger on the operator task and every
container adopts the latest recorded one before each record; a cold start never quietly
undoes a lowering.
"""

from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache, partial
from json import loads
from logging import getLogger
from os import environ
from pathlib import Path
from time import time
from typing import TYPE_CHECKING, Any, Protocol

from boto3 import Session
from boto3 import client as boto_client
from langgraph.checkpoint.base import BaseCheckpointSaver
from primitives.knowledge import KnowledgeStore
from primitives.leases import LeaseStore
from primitives.ledger import EntryKind, LedgerStore, latest_entry, open_task_ids
from primitives.messages import Act, Message, TextPart, data_of, new_message
from primitives.runtime import SubmitResult
from primitives.tasks import TERMINAL, TaskState
from primitives_aws.bedrock import BedrockEmbedder, bedrock_models
from primitives_aws.dynamodb import (
    DynamoKnowledge,
    DynamoLeases,
    DynamoLedger,
    dynamo_checkpointer,
)
from primitives_aws.telegram import (
    COMMAND_TASK,
    SECRET_HEADER,
    SYSTEM,
    BotCall,
    TelegramPort,
    TelegramSendError,
    button_reference,
    http_sender,
)

from incident_responder.aws.env import (
    CHECKPOINT_BUCKET,
    CHECKPOINTS_TABLE,
    DEFAULT_REGION,
    EVENTS_ANALYST_URL,
    FLAGS_PARAMETER,
    KNOWLEDGE_TABLE,
    LEASES_TABLE,
    LEDGER_TABLE,
    ORDERS_ALIAS,
    ORDERS_FUNCTION,
    ORDERS_LOG_GROUP,
    REGION,
    SLO_PROFILE,
    SLOS_PATH,
    TELEGRAM_SECRET_ARN,
    app_config,
    missing,
    orders_world,
)
from incident_responder.aws.ingress import RECIPIENT as ALARM_RECIPIENT
from incident_responder.aws.ingress import alarm_to_message
from incident_responder.config import AUTONOMIES, AppConfig, SloFile, load_slos
from incident_responder.incidents import (
    CLAIM_PREFIX,
    SCAN_LIMIT,
    autonomy_of,
    latest_state,
    open_incidents,
    recorded_autonomy,
)
from incident_responder.system import System, build_system
from incident_responder.topologies import ModelFactory, RemoteFactory
from incident_responder.tracing import (
    configure_tracing,
    langsmith_trace_id,
    traced_run,
    wait_for_all_tracers,
)
from incident_responder.world import World

REQUIRED_ENV = (
    LEDGER_TABLE,
    LEASES_TABLE,
    KNOWLEDGE_TABLE,
    CHECKPOINTS_TABLE,
    SLOS_PATH,
    ORDERS_LOG_GROUP,
    ORDERS_FUNCTION,
    ORDERS_ALIAS,
    FLAGS_PARAMETER,
    TELEGRAM_SECRET_ARN,
)

KIND_ATTRIBUTE = "kind"
SECRET_ATTRIBUTE = "secret_token"
ENCODING_ATTRIBUTE = "body_encoding"
ALARM = "alarm"
TELEGRAM = "telegram"
TICK = "tick"

AGENT_CHANGE = "set_autonomy"
JOINED_PREFIX = "joined:"
EPOCH_PREFIX = "epoch:"
LEASE_TTL = 900.0
STALE_AFTER = 3 * LEASE_TTL
EXPIRY_MARGIN = 300.0
RETRY_DELAY = 60

if TYPE_CHECKING:
    from primitives_aws.a2a import HttpClient

_log = getLogger(__name__)


class VisibilityClient(Protocol):
    """The part of an SQS client the worker uses: changing a received message's visibility."""

    def change_message_visibility(
        self, *, QueueUrl: str, ReceiptHandle: str, VisibilityTimeout: int
    ) -> Any:
        """Make the message ReceiptHandle names visible again after VisibilityTimeout s."""
        ...


def _dynamo_knowledge(table: str, region: str) -> KnowledgeStore:
    """The DynamoDB knowledge store in table, embedding with Titan on Bedrock in region."""
    return DynamoKnowledge(table, BedrockEmbedder(region=region))


def _bedrock_models(model_ids: Mapping[str, str], region: str) -> ModelFactory:
    """The role-to-chat-model factory over Bedrock Converse in region for model_ids."""
    return bedrock_models(model_ids, region=region)


def _sqs_client(region: str) -> VisibilityClient:
    """The SQS client of region the worker shortens failed records' visibility with."""
    return boto_client("sqs", region_name=region)


def a2a_remote(url: str, region: str, client: "HttpClient | None" = None) -> RemoteFactory:
    """Remote actors at url signing with the container's credentials for Lambda in region.

    client replaces the default HTTP client, as tests do. The A2A adapter is imported here,
    so a worker that never serves an analyst remotely never loads it.
    """
    from primitives_aws.a2a import RemoteActor, sigv4_signer

    credentials = Session().get_credentials()
    if credentials is None:
        raise ValueError("no AWS credentials to sign remote analyst requests with")
    signer = sigv4_signer(credentials, region)
    return partial(RemoteActor, url=url, signer=signer, client=client)


def _secrets_manager_value(arn: str, region: str) -> str:
    """The string value of the Secrets Manager secret arn, read in region."""
    response = boto_client("secretsmanager", region_name=region).get_secret_value(SecretId=arn)
    return response["SecretString"]


@dataclass(frozen=True)
class Factories:
    """How the worker reaches each external dependency; the defaults reach AWS and Telegram.

    Stores take their table name (knowledge also the region, for its embedder), models take
    the role-to-model-id map and the region, world takes the environment, the SLOs and the
    clock, secret takes the secret ARN and the region and returns the secret string, sender
    takes the bot token and returns the Bot API caller, remote takes the remote analyst's
    URL and the region and returns the factory of its actor, and queue takes the region and
    returns the SQS client failed records are retried through, tracing_env is the mapping
    LangSmith's key and tracing flag are written to (the process environment), and flush
    sends every pending LangSmith run before a traced run returns. Tests replace any of them.
    """

    ledger: Callable[[str], LedgerStore] = DynamoLedger
    leases: Callable[[str], LeaseStore] = DynamoLeases
    knowledge: Callable[[str, str], KnowledgeStore] = _dynamo_knowledge
    checkpointer: Callable[[str, str | None], BaseCheckpointSaver] = dynamo_checkpointer
    models: Callable[[Mapping[str, str], str], ModelFactory] = _bedrock_models
    world: Callable[[Mapping[str, str], SloFile, Callable[[], float]], World] = orders_world
    secret: Callable[[str, str], str] = _secrets_manager_value
    sender: Callable[[str], BotCall] = http_sender
    remote: Callable[[str, str], RemoteFactory] = a2a_remote
    queue: Callable[[str], VisibilityClient] = _sqs_client
    clock: Callable[[], float] = time
    tracing_env: MutableMapping[str, str] = field(default_factory=lambda: environ)
    flush: Callable[[], None] = wait_for_all_tracers


class CorrelationError(RuntimeError):
    """An SLO claim or alarm routing the Ledger says exists but cannot be read back."""


class Worker:
    """Handles SQS batches for one wired System, delivering what it owes through the port.

    The Worker is the single writer of this container's view of the autonomy profile: it
    adopts the latest profile recorded on the operator task before every record and records
    any change a record made, so containers agree through the Ledger rather than memory.
    """

    def __init__(
        self,
        *,
        system: System,
        slos: SloFile,
        port: TelegramPort,
        clock: Callable[[], float] = time,
        cooldown: float = 3600,
        scan_limit: int = SCAN_LIMIT,
        queue: VisibilityClient | None = None,
        traced: bool = False,
        composition: str = "",
        flush: Callable[[], None] = wait_for_all_tracers,
    ) -> None:
        """Serve system over port, mapping alarms of slos, scanning scan_limit recent tasks.

        clock times SLO claims and closures; cooldown is how long after an incident closes a
        burn alarm of the same SLO still joins it; queue shortens the visibility of failed
        records, and without it they wait out the queue's visibility timeout. When traced, each
        run of a task is one LangSmith trace labelled with composition, and flush sends its
        runs before the run returns.
        """
        self.system = system
        self._slos = slos
        self._port = port
        self._clock = clock
        self._cooldown = cooldown
        self._scan_limit = scan_limit
        self._queue = queue
        self._traced = traced
        self._composition = composition
        self._flush = flush
        self._autonomy_seen = 0
        self._autonomy = system.autonomy.current().name

    def handle(self, event: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
        """Process every record of an SQS batch, reporting the ids of those that raised.

        Each failed record is made visible again after RETRY_DELAY seconds first.
        """
        failures: list[dict[str, str]] = []
        for record in event.get("Records", ()):
            try:
                self.process(record)
            except Exception:
                _log.exception("record %s failed", record.get("messageId"))
                self._retry_soon(record)
                failures.append({"itemIdentifier": str(record.get("messageId", ""))})
        return {"batchItemFailures": failures}

    def _retry_soon(self, record: Mapping[str, Any]) -> None:
        """Shorten record's visibility to RETRY_DELAY seconds; a failure is only logged."""
        url = _queue_url(record.get("eventSourceARN"))
        handle = record.get("receiptHandle")
        if self._queue is None or url is None or not isinstance(handle, str):
            return
        try:
            self._queue.change_message_visibility(
                QueueUrl=url, ReceiptHandle=handle, VisibilityTimeout=RETRY_DELAY
            )
        except Exception as error:
            _log.warning(
                "visibility of %s not shortened: %s", record.get("messageId"), type(error).__name__
            )

    def process(self, record: Mapping[str, Any]) -> None:
        """Handle one SQS record by its kind; an exception means it should be redelivered."""
        kind = _kind(record)
        with self._autonomy_synced():
            if kind == ALARM:
                self._alarm(record)
            elif kind == TELEGRAM:
                self._telegram(record)
            elif kind == TICK:
                self._deliver(self._tick())
            else:
                _log.warning("dropping record %s of unknown kind", record.get("messageId"))

    def submit(self, message: Message) -> SubmitResult:
        """Submit a message from another door, routed, delivering what it produced.

        The autonomy recorded in the Ledger is adopted first and any change the run made is
        recorded after, exactly as for an SQS record. An alarm-shaped message goes through
        its SLO's claim like a burn alarm (P4-R21), so no door opens a second incident for
        an SLO that has one. The result is returned whole, its outbox included, so the door
        can show the caller what was sent.
        """
        with self._autonomy_synced():
            result = self._run(self.route(message))
            self._deliver(result.outbox)
            return result

    def route(self, message: Message) -> Message:
        """message on the task it belongs to: an alarm-shaped one on its SLO's incident.

        A message is alarm-shaped when it requests the incident root and its data names a
        known SLO by a string, as every burn alarm does. Routing is recorded on the
        message's own task, so routing it again, or submitting it after routing, lands on
        the same task. Any other message is returned unchanged.
        """
        known = {spec.name for spec in self._slos.slos}
        slo = data_of(message).get("slo")
        alarm_shaped = (
            message.act is Act.REQUEST
            and message.recipient == ALARM_RECIPIENT
            and isinstance(slo, str)
            and slo in known
        )
        return self._correlated(message) if alarm_shaped else message

    def _run(self, message: Message) -> SubmitResult:
        """Submit message to the runtime, as one LangSmith trace of its task when tracing."""
        with traced_run(
            message.task_id, self._composition, enabled=self._traced, flush=self._flush
        ):
            return self.system.runtime.submit(message)

    def _tick(self) -> list[Message]:
        """Tick the runtime, as one LangSmith trace when tracing and some task is open.

        A tick over an empty open-task index has nothing to do, so it is never traced: the
        schedule fires every few minutes and would otherwise fill the project with empty
        traces.
        """
        busy = self._traced and bool(open_task_ids(self.system.ledger, self._scan_limit))
        with traced_run(TICK, self._composition, enabled=busy, flush=self._flush):
            return self.system.runtime.tick()

    @contextmanager
    def _autonomy_synced(self) -> Iterator[None]:
        """Adopt the recorded autonomy before the block and record any change it made after."""
        self._adopt_autonomy()
        try:
            yield
        finally:
            self._record_agent_change()

    def _alarm(self, record: Mapping[str, Any]) -> None:
        """Open or join the incident a burn alarm event reports; any other event is ignored."""
        message = alarm_to_message(_json(record.get("body")), slos=self._slos)
        if message is None:
            _log.info("ignoring record %s: not a burn alarm", record.get("messageId"))
            return
        self._deliver(self._run(self._correlated(message)).outbox)

    def _correlated(self, alarm: Message) -> Message:
        """alarm moved onto the incident its SLO's claim names, else unchanged.

        Fast and slow burn of one SLO are one incident: an alarm whose own task has not
        started asks the SLO's claim which incident it belongs to. When that is another
        task, the choice is recorded on the alarm's own task under joined:<message id>, so a
        redelivered alarm follows its first routing whatever the claim says by then.
        """
        ledger = self.system.ledger
        key = f"{JOINED_PREFIX}{alarm.id}"
        routed = ledger.find(alarm.task_id, key)
        if routed is None:
            if latest_state(ledger.read(alarm.task_id)) is not None:
                return alarm
            target = self._claim(alarm)
            if target == alarm.task_id:
                return alarm
            payload = {"joined": target, "slo": data_of(alarm).get("slo"), "message": alarm.id}
            routed = ledger.append(
                alarm.task_id, EntryKind.POLICY, payload, dedupe_key=key
            ) or ledger.find(alarm.task_id, key)
        if routed is None:
            raise CorrelationError(f"routing of {alarm.id} was recorded but cannot be read")
        return alarm.model_copy(update={"task_id": routed.payload["joined"]})

    def _claim(self, alarm: Message) -> str:
        """The incident task alarm belongs to, decided by compare-and-set on its SLO's claim.

        The claim task slo:<slo> holds epochs {task, epoch, at}, each appended under the
        dedupe key epoch:<n>, so of two containers deciding at once exactly one wins an epoch
        and the other joins the winner (P4-R16). The latest claim's incident is joined while
        it is open and its last state change is recent enough (see _live_for; P4-R26),
        while it has not started and the claim is younger than a lease, and
        after it completed, with no approval expired, when the alarm's state change predates
        the completion or the completion is within the cool-down. An incident that failed,
        was canceled or rejected, or ran out of time for an approval is never joined once
        closed: a new burn alarm then opens a new incident and pages, since staying silent
        through a live outage is worse than a duplicate page. Otherwise alarm's own task
        claims the next epoch. A lost epoch whose winner cannot be read raises
        CorrelationError, so SQS redelivers the alarm rather than opening a second incident.
        """
        ledger = self.system.ledger
        data = data_of(alarm)
        claim_task = f"{CLAIM_PREFIX}{data.get('slo')}"
        claims = [
            entry.payload
            for entry in ledger.read(claim_task)
            if entry.kind is EntryKind.POLICY and "epoch" in entry.payload
        ]
        epoch = 0
        if claims:
            latest = claims[-1]
            epoch = latest["epoch"]
            if self._joinable(latest, data.get("since")):
                return latest["task"]
        key = f"{EPOCH_PREFIX}{epoch + 1}"
        claim = {"task": alarm.task_id, "epoch": epoch + 1, "at": self._clock()}
        if ledger.append(claim_task, EntryKind.POLICY, claim, dedupe_key=key) is not None:
            return alarm.task_id
        winner = ledger.find(claim_task, key)
        if winner is None:
            raise CorrelationError(f"{claim_task} {key} was taken but cannot be read")
        return winner.payload["task"]

    def _expired(self, task_id: str) -> bool:
        """Whether an approval of the task was denied because nobody answered it in time."""
        return any(
            entry.kind is EntryKind.POLICY and entry.payload.get("reason") == "expired"
            for entry in self.system.ledger.read(task_id)
        )

    def _joinable(self, claim: Mapping[str, Any], since: Any) -> bool:
        """Whether an alarm whose state changed at since still belongs to claim's incident."""
        now = self._clock()
        steps = [
            entry.payload
            for entry in self.system.ledger.read(claim["task"])
            if entry.kind is EntryKind.TASK_STATE
        ]
        if not steps:
            return now - claim["at"] < self.system.runtime.lease_ttl
        state = TaskState(steps[-1]["state"])
        if state not in TERMINAL:
            return now - steps[-1]["at"] < self._live_for(state)
        if state is not TaskState.COMPLETED or self._expired(claim["task"]):
            return False
        closed_at = steps[-1]["at"]
        changed_at = _timestamp(since)
        return (changed_at is not None and changed_at <= closed_at) or (
            now - closed_at < self._cooldown
        )

    def _live_for(self, state: TaskState) -> float:
        """How long an incident may stay in a non-terminal state and still be joined.

        A run that is starting or working is live until the runtime would presume it
        abandoned (stale_after); an approval wait is live until its expiry plus
        EXPIRY_MARGIN, which leaves the ticks time to expire it. Past that the incident is
        stuck, and a burn alarm pages anew rather than joining it silently.
        """
        runtime = self.system.runtime
        if state is TaskState.INPUT_REQUIRED:
            return runtime.timings.expire_after + EXPIRY_MARGIN
        return runtime.stale_after

    def _telegram(self, record: Mapping[str, Any]) -> None:
        """Act on an authenticated webhook update; anything unauthenticated is dropped silently.

        A button press is acknowledged as soon as the update is authenticated, because the
        run it resumes may outlast the time Telegram accepts an answer for.
        """
        if not self._port.verify({SECRET_HEADER: _attribute(record, SECRET_ATTRIBUTE)}):
            _log.warning("dropping record %s: unauthenticated update", record.get("messageId"))
            return
        update = _json(_telegram_body(record))
        try:
            self._port.acknowledge(update)
        except TelegramSendError as error:
            _log.warning("callback query not answered: %s", error)
        message = self._port.to_message(update, task_lookup=self._pending_request)
        if message is None:
            return
        if message.task_id == COMMAND_TASK:
            self._command(message)
            return
        self._deliver(self._run(message).outbox)

    def _pending_request(self, reference: str) -> Message | None:
        """The request a task waits on whose button reference is reference (P4-R12)."""
        return next(
            (
                request
                for request in self.system.runtime.pending_requests()
                if button_reference(request.id) == reference
            ),
            None,
        )

    def _command(self, command: Message) -> None:
        """Record an operator command on the operator task, act on it once and answer it.

        A redelivered command is answered again, but its autonomy change is keyed by the
        command id, so it takes effect at most once.
        """
        ledger = self.system.ledger
        if command.recipient != SYSTEM:
            return
        ledger.append(
            COMMAND_TASK,
            EntryKind.MESSAGE,
            command.model_dump(mode="json"),
            dedupe_key=_message_key(command.id),
        )
        data = data_of(command)
        if data.get("command") == "autonomy":
            act, text = self._set_autonomy(command, data.get("profile"))
        elif data.get("command") == "status":
            act, text = Act.RESULT, self._status()
        else:
            return
        reply = new_message(
            task_id=COMMAND_TASK,
            sender=SYSTEM,
            recipient=command.sender,
            act=act,
            parts=(TextPart(text=text),),
            in_reply_to=command.id,
            causal_parent=command.id,
        )
        ledger.append(
            COMMAND_TASK,
            EntryKind.MESSAGE,
            reply.model_dump(mode="json"),
            dedupe_key=_message_key(reply.id),
        )
        self._deliver([reply])

    def _set_autonomy(self, command: Message, profile: Any) -> tuple[Act, str]:
        """Switch to profile for a bound human, raising or lowering, or refuse an unknown one."""
        if profile not in AUTONOMIES:
            self.system.ledger.append(
                COMMAND_TASK,
                EntryKind.POLICY,
                {
                    "refusal": "unknown-profile",
                    "message": command.id,
                    "from": command.sender,
                    "profile": profile,
                },
                dedupe_key=f"msg-refusal:{command.id}",
            )
            return Act.ERROR, (
                f"Unknown autonomy profile {profile}; choose one of {', '.join(AUTONOMIES)}."
            )
        change = self._record_autonomy(profile, by=command.sender, message=command.id)
        return Act.RESULT, f"Autonomy is now {profile} (was {change['previous']})."

    def _status(self) -> str:
        """The autonomy in force and the open incidents, one per line."""
        found = open_incidents(self.system.ledger, self._scan_limit)
        lines = [f"Autonomy: {self._autonomy}", f"Open incidents: {len(found)}"]
        lines.extend(f"- {i.task_id}: {i.state.value} ({i.slo or 'unknown SLO'})" for i in found)
        return "\n".join(lines)

    def _adopt_autonomy(self) -> None:
        """Apply the latest autonomy change recorded since this container last looked.

        A container that has not looked yet reads the operator task back from its newest
        entry only as far as the latest change, noting the newest seq first so a change
        recorded meanwhile is still read on the next record.
        """
        if self._autonomy_seen == 0:
            self._adopt_recorded_autonomy()
            return
        for entry in self.system.ledger.read(COMMAND_TASK, after_seq=self._autonomy_seen):
            self._autonomy_seen = entry.seq
            profile = autonomy_of(entry)
            if profile is not None:
                self.system.autonomy.set(profile)
                self._autonomy = profile

    def _adopt_recorded_autonomy(self) -> None:
        """Adopt the latest recorded autonomy and remember the operator task's newest seq."""
        ledger = self.system.ledger
        newest = latest_entry(ledger, COMMAND_TASK, lambda entry: True)
        if newest is None:
            return
        self._autonomy_seen = newest.seq
        profile = recorded_autonomy(ledger)
        if profile is not None:
            self.system.autonomy.set(profile)
            self._autonomy = profile

    def _record_agent_change(self) -> None:
        """Record a change the last record made through the set_autonomy capability."""
        current = self.system.autonomy.current().name
        if current != self._autonomy:
            self._record_autonomy(current, by=AGENT_CHANGE)

    def _record_autonomy(
        self, profile: str, *, by: str, message: str | None = None
    ) -> Mapping[str, Any]:
        """Record profile as the autonomy in force from now on, apply it, return the record.

        A change made for a command is keyed autonomy:<command id>; when that command's
        change is already recorded, the recorded change is returned and nothing is applied,
        since every container adopts recorded changes before each record.
        """
        payload: dict[str, Any] = {"autonomy": profile, "previous": self._autonomy, "by": by}
        key = None
        if message is not None:
            payload["message"] = message
            key = f"autonomy:{message}"
        ledger = self.system.ledger
        if ledger.append(COMMAND_TASK, EntryKind.POLICY, payload, dedupe_key=key) is None:
            recorded = ledger.find(COMMAND_TASK, key) if key is not None else None
            return recorded.payload if recorded is not None else payload
        self.system.autonomy.set(profile)
        self._autonomy = profile
        return payload

    def _deliver(self, messages: Iterable[Message]) -> None:
        """Send each message through the port once; a failed send is logged, never retried."""
        for message in messages:
            try:
                self._port.deliver(message)
            except Exception as error:
                reason = (
                    str(error) if isinstance(error, TelegramSendError) else type(error).__name__
                )
                _log.error("delivery of %s to %s failed: %s", message.id, message.recipient, reason)


def build_worker(env: Mapping[str, str], *, factories: Factories | None = None) -> Worker:
    """Wire the deployed responder from env: stores, models, world, SLOs and the Telegram port.

    The required variables are LEDGER_TABLE, LEASES_TABLE, KNOWLEDGE_TABLE,
    CHECKPOINTS_TABLE, SLOS_PATH, ORDERS_LOG_GROUP, ORDERS_FUNCTION, ORDERS_ALIAS,
    FLAGS_PARAMETER and TELEGRAM_SECRET_ARN; missing ones raise one ValueError naming them
    all. CHECKPOINT_BUCKET, SLO_PROFILE, APP_CONFIG_PATH (else AppConfig defaults), MODEL_IDS
    (a JSON object of role to model id, overriding the config) and AWS_REGION are optional.
    When the config serves the events analyst remotely, EVENTS_ANALYST_URL is required too and
    the analyst is reached there over A2A, its requests signed with SigV4 for Lambda.
    Whatever the config says, the runtime holds leases for 900 s and presumes a task
    abandoned after three leases, because an inline run may last up to the Lambda maximum,
    and scans the SCAN_LIMIT most recent tasks, as the worker's own views do.
    The Telegram secret is a JSON object with `token`, `secret` and `chats`, which maps each
    bound private chat id to the human actor it speaks for; it is read once, here.
    LangSmith tracing is opt-in: only when LANGSMITH_TRACING is true is the key read, once, from
    the secret LANGSMITH_SECRET_ARN names and set as LANGSMITH_API_KEY in the process
    environment (never logged); each runtime run of a task is then one trace and every
    entry it appends carries the trace id. Routing and control records the Worker writes
    itself (joined:, SLO claims, operator commands, autonomy) happen outside traces and are
    unstamped; a failed key read sets LANGSMITH_TRACING to false.
    """
    made = factories if factories is not None else Factories()
    missing(env, REQUIRED_ENV)
    region = env.get(REGION) or DEFAULT_REGION
    config = AppConfig.model_validate(
        app_config(env).model_dump()
        | {"lease_ttl": LEASE_TTL, "stale_after": STALE_AFTER, "scan_limit": SCAN_LIMIT}
    )
    slos = load_slos(Path(env[SLOS_PATH]), env.get(SLO_PROFILE) or None)
    remote = None
    if config.events_analyst == "remote":
        missing(env, (EVENTS_ANALYST_URL,))
        remote = made.remote(env[EVENTS_ANALYST_URL], region)
    port = _telegram_port(made.secret(env[TELEGRAM_SECRET_ARN], region), made.sender)
    traced = configure_tracing(env, made.secret, region, target=made.tracing_env)
    system = build_system(
        config,
        slos=slos,
        world=made.world(env, slos, made.clock),
        knowledge=made.knowledge(env[KNOWLEDGE_TABLE], region),
        models=made.models(config.models, region),
        ledger=made.ledger(env[LEDGER_TABLE]),
        leases=made.leases(env[LEASES_TABLE]),
        checkpointer=made.checkpointer(env[CHECKPOINTS_TABLE], env.get(CHECKPOINT_BUCKET) or None),
        clock=made.clock,
        remote=remote,
        trace_id=langsmith_trace_id if traced else None,
    )
    return Worker(
        system=system,
        slos=slos,
        port=port,
        clock=made.clock,
        cooldown=config.cooldown_seconds,
        queue=made.queue(region),
        traced=traced,
        composition=config.composition,
        flush=made.flush,
    )


@cache
def _container_worker() -> Worker:
    """The worker of this Lambda container, built on first use; a failed build is retried."""
    return build_worker(environ)


def handler(event: dict, context: Any) -> dict:
    """Lambda entry point for SQS batches, answering with the partial batch failure response."""
    return _container_worker().handle(event)


def _telegram_port(raw: str, sender: Callable[[str], BotCall]) -> TelegramPort:
    """The port the Telegram secret describes; a malformed secret is reported without its value."""
    document = _json(raw)
    chats = document.get("chats") if isinstance(document, dict) else None
    token = document.get("token") if isinstance(document, dict) else None
    secret = document.get("secret") if isinstance(document, dict) else None
    valid = (
        isinstance(chats, dict)
        and all(chat.isdigit() for chat in chats)
        and all(isinstance(human, str) and human.strip() for human in chats.values())
        and isinstance(token, str)
        and isinstance(secret, str)
    )
    if not valid:
        raise ValueError("Telegram secret must be a JSON object with token, secret and chats")
    bindings = {int(chat): human for chat, human in chats.items()}
    return TelegramPort(token, secret, bindings, send=sender(token))


def _kind(record: Mapping[str, Any]) -> str | None:
    """Which door a record came through, from its kind attribute or, failing that, its body."""
    declared = _attribute(record, KIND_ATTRIBUTE)
    if declared is not None:
        return declared
    body = _json(record.get("body"))
    if isinstance(body, Mapping):
        if "detail-type" in body:
            return ALARM
        if body.get("kind") == TICK:
            return TICK
    return None


def _queue_url(arn: Any) -> str | None:
    """The URL of the SQS queue arn names, None when arn is not an SQS queue ARN."""
    if not isinstance(arn, str):
        return None
    fields = arn.split(":")
    if len(fields) != 6 or fields[:3] != ["arn", "aws", "sqs"]:
        return None
    _, _, _, region, account, name = fields
    return f"https://sqs.{region}.amazonaws.com/{account}/{name}"


def _attribute(record: Mapping[str, Any], name: str) -> str | None:
    """The string value of a message attribute of an SQS record, None when absent."""
    attributes = record.get("messageAttributes")
    attribute = attributes.get(name) if isinstance(attributes, Mapping) else None
    value = attribute.get("stringValue") if isinstance(attribute, Mapping) else None
    return value if isinstance(value, str) else None


def _telegram_body(record: Mapping[str, Any]) -> str | None:
    """The raw webhook body of a record, decoded when body_encoding says base64."""
    body = record.get("body")
    if not isinstance(body, str) or _attribute(record, ENCODING_ATTRIBUTE) != "base64":
        return body if isinstance(body, str) else None
    try:
        return b64decode(body, validate=True).decode()
    except (Base64Error, UnicodeDecodeError):
        return None


def _json(text: Any) -> Any:
    """text parsed as JSON, or None when it is not a JSON string."""
    if not isinstance(text, str):
        return None
    try:
        return loads(text)
    except ValueError:
        return None


def _timestamp(value: Any) -> float | None:
    """Seconds since the epoch of an ISO 8601 time with an offset, None when it is not one."""
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment.timestamp() if moment.tzinfo is not None else None


def _message_key(message_id: str) -> str:
    """The Ledger dedupe key a message is recorded under, as the runtime records them."""
    return f"msg:{message_id}"
