from base64 import b64encode
from datetime import UTC, datetime
from json import dumps
from pathlib import Path

import pytest
from conftest import CONFIG, KNOWLEDGE_ROOT, Clock
from incident_responder import incidents as incidents_module
from incident_responder.aws import worker as worker_module
from incident_responder.aws.worker import (
    CorrelationError,
    Factories,
    Worker,
    build_worker,
    handler,
)
from incident_responder.aws.world import VERIFY_MAX_WAIT_SECONDS
from incident_responder.corpus import ingest_corpus
from incident_responder.incidents import open_incidents
from incident_responder.offline import scripted_models
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from langgraph.checkpoint.memory import InMemorySaver
from primitives.adapters.memory import (
    HashingEmbedder,
    InMemoryKnowledge,
    InMemoryLeases,
    InMemoryLedger,
)
from primitives.ledger import EntryKind
from primitives.messages import Act, new_message
from primitives.state import checkpoint_serde
from primitives.tasks import TERMINAL, TaskState
from primitives_aws.telegram import COMMAND_TASK, TelegramSendError, button_reference

TOKEN = "123456:ABC-def_ghi"
SECRET = "webhook-Secret_1"
ON_CALL_CHAT = 1001
STRANGER_CHAT = 6666
SECRET_ARN = "arn:aws:secretsmanager:us-east-1:123456789012:secret:telegram"
SCENARIO = SCENARIOS["bad-deploy"]
SLO = SCENARIO.alarm_slo
SINCE = "2026-12-01T10:00:00.000+0000"

ENV = {
    "LEDGER_TABLE": "ledger",
    "LEASES_TABLE": "leases",
    "KNOWLEDGE_TABLE": "knowledge",
    "CHECKPOINTS_TABLE": "checkpoints",
    "CHECKPOINT_BUCKET": "checkpoints-bucket",
    "SLOS_PATH": str(CONFIG / "slos.yaml"),
    "APP_CONFIG_PATH": str(CONFIG / "app.yaml"),
    "ORDERS_LOG_GROUP": "/aws/lambda/orders",
    "ORDERS_FUNCTION": "orders",
    "ORDERS_ALIAS": "live",
    "FLAGS_PARAMETER": "/orders/faults",
    "TELEGRAM_SECRET_ARN": SECRET_ARN,
    "AWS_REGION": "us-east-1",
}


class Bot:
    """A fake Bot API: records every call and fails the methods it is told to."""

    def __init__(self):
        self.calls = []
        self.failing = set()
        self.failures_left = 0

    def __call__(self, method, payload):
        self.calls.append((method, payload))
        if method in self.failing:
            raise TelegramSendError(method, "HTTP 502")
        if self.failures_left > 0:
            self.failures_left -= 1
            raise TelegramSendError(method, "HTTP 502")
        return {"ok": True}

    def sent(self):
        return [payload for method, payload in self.calls if method == "sendMessage"]

    def answered(self):
        return [p for m, p in self.calls if m == "answerCallbackQuery"]


class Queue:
    """A fake SQS client recording visibility changes, failing them when told to."""

    def __init__(self):
        self.changes = []
        self.failing = False

    def change_message_visibility(self, **request):
        self.changes.append(request)
        if self.failing:
            raise RuntimeError("SQS unavailable")


class Deployment:
    """Fakes for every dependency of the worker; durable ones outlive a single worker."""

    def __init__(self):
        self.clock = Clock(SCENARIO.alarm_at)
        self.ledger = InMemoryLedger()
        self.leases = InMemoryLeases()
        self.checkpointer = InMemorySaver(serde=checkpoint_serde())
        self.knowledge = InMemoryKnowledge(HashingEmbedder())
        ingest_corpus(self.knowledge, KNOWLEDGE_ROOT)
        self.world = SimulatedWorld(SCENARIO, self.clock, start=0)
        self.bot = Bot()
        self.secret_reads = []
        self.built = []
        self.queue = Queue()
        self.queue_regions = []

    def secret(self, arn, region):
        self.secret_reads.append((arn, region))
        return dumps({"token": TOKEN, "secret": SECRET, "chats": {str(ON_CALL_CHAT): "on-call"}})

    def factories(self):
        def built(name, value):
            self.built.append(name)
            return value

        return Factories(
            ledger=lambda table: built(f"ledger:{table}", self.ledger),
            leases=lambda table: built(f"leases:{table}", self.leases),
            knowledge=lambda table, region: built(f"knowledge:{table}", self.knowledge),
            checkpointer=lambda table, bucket: built(
                f"checkpointer:{table}:{bucket}", self.checkpointer
            ),
            models=lambda ids, region: scripted_models("bad-deploy", "hierarchical", "react"),
            world=lambda env, slos, clock: self.world.as_world(),
            secret=self.secret,
            sender=lambda token: self.bot,
            queue=lambda region: self.queue_regions.append(region) or self.queue,
            clock=self.clock,
        )

    def worker(self, env=ENV):
        return build_worker(env, factories=self.factories())


@pytest.fixture
def deployment():
    return Deployment()


def record(body, message_id, **attributes):
    return {
        "messageId": message_id,
        "body": body if isinstance(body, str) else dumps(body),
        "messageAttributes": {
            name: {"stringValue": value, "dataType": "String"} for name, value in attributes.items()
        },
    }


def alarm_event(burn="fast", event_id="evt-1", since=SINCE, state="ALARM", slo=SLO):
    return {
        "version": "0",
        "id": event_id,
        "source": "aws.cloudwatch",
        "detail-type": "CloudWatch Alarm State Change",
        "detail": {
            "alarmName": f"{slo}-{burn}-burn",
            "state": {"value": state, "timestamp": since},
        },
    }


def alarm_record(message_id="m-alarm", **event):
    return record(alarm_event(**event), message_id, kind="alarm")


def telegram_record(update, message_id="m-tg", secret=SECRET):
    attributes = {"kind": "telegram"}
    if secret is not None:
        attributes["secret_token"] = secret
    return record(update, message_id, **attributes)


def text_update(text, update_id=1, chat=ON_CALL_CHAT):
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": {"id": chat, "is_bot": False},
            "chat": {"id": chat, "type": "private"},
            "text": text,
        },
    }


def button_update(data, update_id=2, chat=ON_CALL_CHAT):
    return {
        "update_id": update_id,
        "callback_query": {
            "id": f"cbq-{update_id}",
            "from": {"id": chat, "is_bot": False},
            "message": {"message_id": 9, "chat": {"id": chat, "type": "private"}},
            "data": data,
        },
    }


def batch(*records):
    return {"Records": list(records)}


def incident_task(burn="fast"):
    return f"inc-{SLO}-{burn}-burn-{SINCE}"


def approval_buttons(bot):
    return [
        sent["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
        for sent in bot.sent()
        if "reply_markup" in sent
    ]


def operator_entries(ledger, kind):
    return [e.payload for e in ledger.read(COMMAND_TASK) if e.kind is kind]


def test_alarm_opens_an_incident_and_delivers_its_approval_request(deployment):
    worker = deployment.worker()
    assert worker.handle(batch(alarm_record())) == {"batchItemFailures": []}
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    (request,) = worker.system.runtime.pending_requests()
    assert approval_buttons(deployment.bot) == [f"approve:{button_reference(request.id)}"]
    assert {sent["chat_id"] for sent in deployment.bot.sent()} == {ON_CALL_CHAT}


def test_approve_button_resumes_the_incident_and_answers_the_query(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    (button,) = approval_buttons(deployment.bot)
    sent_before = len(deployment.bot.sent())
    result = worker.handle(batch(telegram_record(button_update(button))))
    assert result == {"batchItemFailures": []}
    assert deployment.bot.answered() == [{"callback_query_id": "cbq-2"}]
    assert worker.system.runtime.state(incident_task()) is TaskState.COMPLETED
    assert worker.system.runtime.pending_requests() == []
    assert len(deployment.bot.sent()) > sent_before


def test_mixed_batch_is_handled_record_by_record(deployment):
    worker = deployment.worker()
    result = worker.handle(
        batch(
            alarm_record("m-1"),
            telegram_record(text_update("/status"), "m-2"),
            record({"kind": "tick"}, "m-3", kind="tick"),
            record("not json at all", "m-4", kind="mystery"),
            record("{broken", "m-5", kind="alarm"),
        )
    )
    assert result == {"batchItemFailures": []}
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    status = [s["text"] for s in deployment.bot.sent() if "Open incidents" in s["text"]]
    assert len(status) == 1
    assert f"{incident_task()}: input-required ({SLO})" in status[0]


def test_poisoned_record_fails_alone(deployment, monkeypatch):
    worker = deployment.worker()
    submit = worker.system.runtime.submit

    def flaky(message):
        if message.id == "eventbridge:poison":
            raise RuntimeError("store unavailable")
        return submit(message)

    monkeypatch.setattr(worker.system.runtime, "submit", flaky)
    result = worker.handle(
        batch(
            alarm_record("m-poison", event_id="poison", slo="checkout-latency"),
            alarm_record("m-good"),
            telegram_record(text_update("/status"), "m-status"),
        )
    )
    assert result == {"batchItemFailures": [{"itemIdentifier": "m-poison"}]}
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    assert any("Open incidents: 1" in s["text"] for s in deployment.bot.sent())


@pytest.mark.parametrize(
    "event",
    [
        alarm_event(state="OK"),
        alarm_event(state="INSUFFICIENT_DATA"),
        {**alarm_event(), "detail": {**alarm_event()["detail"], "alarmName": f"{SLO}-burn"}},
        {**alarm_event(), "detail": {**alarm_event()["detail"], "alarmName": f"{SLO}-fast"}},
        alarm_event(slo="unknown-slo"),
        {**alarm_event(), "source": "aws.ec2"},
    ],
)
def test_events_other_than_burn_alarms_open_nothing(deployment, event):
    worker = deployment.worker()
    assert worker.handle(batch(record(event, "m-1"))) == {"batchItemFailures": []}
    assert deployment.ledger.task_ids() == []
    assert deployment.bot.calls == []


def test_eventbridge_records_without_a_kind_attribute_are_alarms(deployment):
    worker = deployment.worker()
    worker.handle(batch(record(alarm_event(), "m-1")))
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED


def test_tick_reminds_the_approver_of_a_waiting_request(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    sent_before = len(deployment.bot.sent())
    deployment.clock.now += 301
    assert worker.handle(batch(record({"kind": "tick"}, "m-tick"))) == {"batchItemFailures": []}
    reminders = deployment.bot.sent()[sent_before:]
    assert len(reminders) == 1
    assert "reminder" in reminders[0]["text"]
    assert reminders[0]["chat_id"] == ON_CALL_CHAT


def test_tick_expires_a_request_nobody_answered(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    deployment.clock.now += 1801
    worker.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    assert worker.system.runtime.state(incident_task()) in TERMINAL
    assert worker.system.runtime.pending_requests() == []


def test_failed_send_is_logged_not_retried_and_does_not_fail_the_record(deployment, caplog):
    worker = deployment.worker()
    deployment.bot.failing.add("sendMessage")
    assert worker.handle(batch(alarm_record())) == {"batchItemFailures": []}
    attempts = len(deployment.bot.sent())
    assert attempts >= 1
    assert "delivery of approval:" in caplog.text
    assert TOKEN not in caplog.text
    deployment.bot.failing.clear()
    worker.handle(batch(alarm_record()))
    worker.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    assert len(deployment.bot.sent()) == attempts


def test_every_outbox_message_is_attempted_when_one_send_fails(deployment, monkeypatch):
    worker = deployment.worker()
    owed = [
        new_message(task_id="t", sender="escalation", recipient="on-call", act=Act.INFORM),
        new_message(task_id="t", sender="remediator", recipient="on-call", act=Act.INFORM),
    ]
    monkeypatch.setattr(worker.system.runtime, "tick", lambda: owed)
    deployment.bot.failures_left = 1
    assert worker.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick"))) == {
        "batchItemFailures": []
    }
    assert [sent["text"].splitlines()[0] for sent in deployment.bot.sent()] == [
        "[t] inform from escalation",
        "[t] inform from remediator",
    ]


def test_unauthenticated_updates_are_dropped_silently(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    (button,) = approval_buttons(deployment.bot)
    calls = len(deployment.bot.calls)
    for secret in (None, "wrong-secret", SECRET.upper()):
        update = button_update(button)
        assert worker.handle(batch(telegram_record(update, secret=secret))) == {
            "batchItemFailures": []
        }
    assert len(deployment.bot.calls) == calls
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED


def test_button_press_from_an_unbound_chat_never_becomes_an_approval(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    (button,) = approval_buttons(deployment.bot)
    worker.handle(batch(telegram_record(button_update(button, chat=STRANGER_CHAT))))
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    messages = [e for e in deployment.ledger.read(incident_task()) if e.kind is EntryKind.MESSAGE]
    assert not any(e.payload["act"] in (Act.APPROVE, Act.REJECT) for e in messages)


def test_button_for_a_request_no_longer_pending_does_nothing(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    (button,) = approval_buttons(deployment.bot)
    worker.handle(batch(telegram_record(button_update(button))))
    sent = len(deployment.bot.sent())
    worker.handle(batch(telegram_record(button_update(button, update_id=3))))
    assert len(deployment.bot.sent()) == sent
    assert deployment.bot.answered()[-1] == {"callback_query_id": "cbq-3"}


def test_base64_encoded_webhook_bodies_are_decoded(deployment):
    worker = deployment.worker()
    body = b64encode(dumps(text_update("/status")).encode()).decode()
    worker.handle(
        batch(
            record(body, "m-1", kind="telegram", secret_token=SECRET, body_encoding="base64"),
            record("@@@", "m-2", kind="telegram", secret_token=SECRET, body_encoding="base64"),
        )
    )
    assert [s["text"].splitlines()[0] for s in deployment.bot.sent()] == [
        "[operator] result from system"
    ]


def test_slow_burn_of_an_open_incident_joins_it(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record("m-1")))
    worker.handle(batch(alarm_record("m-2", burn="slow", event_id="evt-2")))
    incidents = open_incidents(deployment.ledger)
    assert [i.task_id for i in incidents] == [incident_task("fast")]
    joined = deployment.ledger.find(incident_task("fast"), "msg:eventbridge:evt-2")
    assert joined is not None
    assert deployment.ledger.find(incident_task("slow"), "joined:eventbridge:evt-2").payload[
        "joined"
    ] == incident_task("fast")


def test_a_redelivered_joined_alarm_keeps_its_first_routing(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record("m-1")))
    slow = alarm_record("m-2", burn="slow", event_id="evt-2")
    worker.handle(batch(slow))
    deployment.clock.now += 1801
    worker.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    assert open_incidents(deployment.ledger) == []
    worker.handle(batch(slow))
    kinds = {e.kind for e in deployment.ledger.read(incident_task("slow"))}
    assert kinds == {EntryKind.POLICY}


def iso(seconds):
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S.000+0000")


def closed_incident(deployment):
    """A worker whose fast-burn incident was approved to completion, with its closing time."""
    worker = deployment.worker()
    worker.handle(batch(alarm_record("m-1", since=iso(deployment.clock.now))))
    (button,) = approval_buttons(deployment.bot)
    worker.handle(batch(telegram_record(button_update(button))))
    task = f"inc-{SLO}-fast-burn-{iso(SCENARIO.alarm_at)}"
    assert worker.system.runtime.state(task) is TaskState.COMPLETED
    return worker, task, deployment.clock.now


def test_a_slow_burn_predating_the_closure_joins_the_closed_incident(deployment):
    worker, task, closed_at = closed_incident(deployment)
    sent = len(deployment.bot.sent())
    deployment.clock.now = closed_at + 7200
    since = iso(closed_at - 60)
    worker.handle(batch(alarm_record("m-2", burn="slow", event_id="evt-2", since=since)))
    slow = f"inc-{SLO}-slow-burn-{since}"
    assert not any(e.kind is EntryKind.TASK_STATE for e in deployment.ledger.read(slow))
    assert deployment.ledger.find(task, "msg:eventbridge:evt-2") is not None
    errors = [
        e.payload["parts"][0]["data"]
        for e in deployment.ledger.read(task)
        if e.kind is EntryKind.MESSAGE and e.payload["act"] == Act.ERROR
    ]
    assert errors[-1]["error"] == "task-closed"
    assert len(deployment.bot.sent()) == sent


def test_a_burn_alarm_within_the_cooldown_joins_the_closed_incident(deployment):
    worker, task, closed_at = closed_incident(deployment)
    deployment.clock.now = closed_at + 3599
    since = iso(closed_at + 3000)
    worker.handle(batch(alarm_record("m-2", burn="slow", event_id="evt-2", since=since)))
    assert deployment.ledger.find(task, "msg:eventbridge:evt-2") is not None
    assert open_incidents(deployment.ledger) == []


def test_an_alarm_after_the_cooldown_opens_a_new_incident(deployment):
    worker, task, closed_at = closed_incident(deployment)
    deployment.clock.now = closed_at + 3601
    since = iso(closed_at + 3601)
    worker.handle(batch(alarm_record("m-2", event_id="evt-9", since=since)))
    reopened = f"inc-{SLO}-fast-burn-{since}"
    assert deployment.ledger.find(reopened, "msg:eventbridge:evt-9") is not None
    assert deployment.ledger.find(reopened, "joined:eventbridge:evt-9") is None
    assert deployment.ledger.find(task, "msg:eventbridge:evt-9") is None


def ended_incident(deployment, task, states):
    """A claim of SLO naming task, whose recorded lifecycle ends in the last of states."""
    deployment.ledger.append(
        f"slo:{SLO}",
        EntryKind.POLICY,
        {"task": task, "epoch": 1, "at": deployment.clock.now},
        dedupe_key="epoch:1",
    )
    for step, state in enumerate(states):
        deployment.ledger.append(
            task,
            EntryKind.TASK_STATE,
            {"state": state, "at": deployment.clock.now},
            dedupe_key=f"state:{task}:{step}",
        )


@pytest.mark.parametrize(
    "states",
    [("submitted", "working", "failed"), ("submitted", "rejected"), ("submitted", "canceled")],
)
def test_an_alarm_after_an_incident_that_did_not_complete_pages_again(deployment, states):
    ended_incident(deployment, "inc-ended", states)
    worker = deployment.worker()
    deployment.clock.now += 60
    worker.handle(batch(alarm_record()))
    assert deployment.ledger.find("inc-ended", "msg:eventbridge:evt-1") is None
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    assert approval_buttons(deployment.bot)


def test_a_completed_incident_within_the_cooldown_is_still_joined(deployment):
    ended_incident(deployment, "inc-ended", ("submitted", "working", "completed"))
    worker = deployment.worker()
    deployment.clock.now += 60
    worker.handle(batch(alarm_record()))
    assert deployment.ledger.find("inc-ended", "msg:eventbridge:evt-1") is not None
    assert deployment.bot.sent() == []


def test_an_alarm_after_an_expired_incident_pages_again(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record("m-1", since=iso(deployment.clock.now))))
    deployment.clock.now += 1801
    worker.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    first = f"inc-{SLO}-fast-burn-{iso(SCENARIO.alarm_at)}"
    assert worker.system.runtime.state(first) in TERMINAL
    since = iso(deployment.clock.now)
    worker.handle(batch(alarm_record("m-2", burn="slow", event_id="evt-2", since=since)))
    assert deployment.ledger.find(first, "msg:eventbridge:evt-2") is None
    assert deployment.ledger.find(f"inc-{SLO}-slow-burn-{since}", "msg:eventbridge:evt-2")


class MissingWinnerLedger:
    """A ledger view whose dedupe reports a clash but whose lookup cannot find the winner."""

    def __init__(self, inner):
        self._inner = inner

    def append(self, task_id, kind, payload, **options):
        if task_id.startswith("slo:"):
            return None
        return self._inner.append(task_id, kind, payload, **options)

    def find(self, task_id, dedupe_key):
        if task_id.startswith("slo:"):
            return None
        return self._inner.find(task_id, dedupe_key)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_a_lost_claim_whose_winner_cannot_be_read_fails_the_record(deployment):
    view = MissingWinnerLedger(deployment.ledger)
    factories = Factories(**{**vars(deployment.factories()), "ledger": lambda table: view})
    worker = build_worker(ENV, factories=factories)
    result = worker.handle(batch(alarm_record("m-1")))
    assert result == {"batchItemFailures": [{"itemIdentifier": "m-1"}]}
    assert deployment.ledger.find(incident_task(), "msg:eventbridge:evt-1") is None


class UnreadableRoutingLedger:
    """A ledger view whose joined: routing records clash but can never be read back."""

    def __init__(self, inner):
        self._inner = inner

    def append(self, task_id, kind, payload, **options):
        if (options.get("dedupe_key") or "").startswith("joined:"):
            return None
        return self._inner.append(task_id, kind, payload, **options)

    def find(self, task_id, dedupe_key):
        if dedupe_key.startswith("joined:"):
            return None
        return self._inner.find(task_id, dedupe_key)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_a_routing_that_cannot_be_read_back_fails_the_record(deployment):
    deployment.worker().handle(batch(alarm_record("m-1")))
    view = UnreadableRoutingLedger(deployment.ledger)
    factories = Factories(**{**vars(deployment.factories()), "ledger": lambda table: view})
    worker = build_worker(ENV, factories=factories)
    slow = alarm_record("m-2", burn="slow", event_id="evt-2")
    with pytest.raises(CorrelationError, match="routing of eventbridge:evt-2"):
        worker.process(slow)
    assert worker.handle(batch(slow)) == {"batchItemFailures": [{"itemIdentifier": "m-2"}]}
    assert deployment.ledger.find(incident_task("fast"), "msg:eventbridge:evt-2") is None
    assert deployment.ledger.read(incident_task("slow")) == []


class InterleavingLedger:
    """A ledger view that lets another container act just before this one claims an SLO."""

    def __init__(self, inner, before_claim):
        self._inner = inner
        self._before_claim = before_claim

    def append(self, task_id, kind, payload, **options):
        if task_id.startswith("slo:") and self._before_claim is not None:
            other, self._before_claim = self._before_claim, None
            other()
        return self._inner.append(task_id, kind, payload, **options)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_two_containers_deciding_at_once_open_one_incident(deployment):
    first = deployment.worker()
    fast = alarm_record("m-1")
    view = InterleavingLedger(deployment.ledger, lambda: first.handle(batch(fast)))
    factories = Factories(**{**vars(deployment.factories()), "ledger": lambda table: view})
    second = build_worker(ENV, factories=factories)
    second.handle(batch(alarm_record("m-2", burn="slow", event_id="evt-2")))
    assert [i.task_id for i in open_incidents(deployment.ledger)] == [incident_task("fast")]
    assert deployment.ledger.find(incident_task("fast"), "msg:eventbridge:evt-2") is not None
    assert not any(
        e.kind is EntryKind.TASK_STATE for e in deployment.ledger.read(incident_task("slow"))
    )


def unstarted_claim(deployment, age):
    deployment.ledger.append(
        f"slo:{SLO}",
        EntryKind.POLICY,
        {"task": "inc-unstarted", "epoch": 1, "at": deployment.clock.now - age},
        dedupe_key="epoch:1",
    )


def test_an_alarm_joins_a_claim_whose_incident_is_still_starting(deployment):
    unstarted_claim(deployment, age=60)
    deployment.worker().handle(batch(alarm_record()))
    assert deployment.ledger.find("inc-unstarted", "msg:eventbridge:evt-1") is not None


def test_a_claim_whose_incident_never_started_is_taken_over_after_the_lease(deployment):
    unstarted_claim(deployment, age=901)
    worker = deployment.worker()
    worker.handle(batch(alarm_record()))
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    assert deployment.ledger.find(f"slo:{SLO}", "epoch:2").payload["task"] == incident_task()


def test_worker_runtime_scans_as_many_tasks_as_the_worker(deployment):
    assert deployment.worker().system.runtime.scan_limit == worker_module.SCAN_LIMIT == 100


def test_worker_leases_outlast_the_longest_inline_run(deployment):
    runtime = deployment.worker().system.runtime
    assert runtime.lease_ttl == 900
    assert runtime.lease_ttl >= VERIFY_MAX_WAIT_SECONDS + 300


def test_alarms_of_other_slos_open_their_own_incident(deployment):
    worker = deployment.worker()
    worker.handle(batch(alarm_record("m-1")))
    latency_task = f"inc-checkout-latency-fast-burn-{SINCE}"
    deployment.leases.acquire(latency_task, "other-container", 300, deployment.clock())
    worker.handle(batch(alarm_record("m-2", event_id="evt-2", slo="checkout-latency")))
    assert {i.slo for i in open_incidents(deployment.ledger)} == {SLO, "checkout-latency"}


def test_autonomy_command_raises_the_profile_and_is_recorded(deployment):
    worker = deployment.worker()
    assert worker.system.autonomy.current().name == "balanced"
    worker.handle(batch(telegram_record(text_update("/autonomy bold"))))
    assert worker.system.autonomy.current().name == "bold"
    (change,) = operator_entries(deployment.ledger, EntryKind.POLICY)
    assert change == {
        "autonomy": "bold",
        "previous": "balanced",
        "by": "on-call",
        "message": "telegram:1",
    }
    (reply,) = deployment.bot.sent()
    assert reply["chat_id"] == ON_CALL_CHAT
    assert "Autonomy is now bold (was balanced)." in reply["text"]


def test_autonomy_command_lowers_the_profile(deployment):
    worker = deployment.worker()
    worker.handle(batch(telegram_record(text_update("/autonomy cautious"))))
    assert worker.system.autonomy.current().name == "cautious"


def test_unknown_autonomy_profile_is_refused(deployment):
    worker = deployment.worker()
    worker.handle(batch(telegram_record(text_update("/autonomy reckless"))))
    assert worker.system.autonomy.current().name == "balanced"
    (refusal,) = operator_entries(deployment.ledger, EntryKind.POLICY)
    assert refusal["refusal"] == "unknown-profile"
    (reply,) = deployment.bot.sent()
    assert reply["text"].startswith("[operator] error from system")
    assert "cautious, balanced, bold" in reply["text"]


def test_redelivered_autonomy_command_applies_once(deployment):
    worker = deployment.worker()
    command = telegram_record(text_update("/autonomy bold"))
    worker.handle(batch(command))
    worker.handle(batch(command))
    assert len(operator_entries(deployment.ledger, EntryKind.POLICY)) == 1
    assert worker.system.autonomy.current().name == "bold"
    first, again = deployment.bot.sent()
    assert first == again
    assert "Autonomy is now bold (was balanced)." in again["text"]


def test_a_command_recorded_before_a_crash_is_finished_on_redelivery(deployment, monkeypatch):
    worker = deployment.worker()
    command = telegram_record(text_update("/autonomy bold"))
    monkeypatch.setattr(worker, "_deliver", lambda messages: (_ for _ in ()).throw(OSError()))
    assert worker.handle(batch(command))["batchItemFailures"] == [{"itemIdentifier": "m-tg"}]
    monkeypatch.undo()
    worker.handle(batch(command))
    assert len(operator_entries(deployment.ledger, EntryKind.POLICY)) == 1
    (reply,) = deployment.bot.sent()
    assert "Autonomy is now bold (was balanced)." in reply["text"]


def test_autonomy_command_from_an_unbound_chat_is_ignored(deployment):
    worker = deployment.worker()
    worker.handle(batch(telegram_record(text_update("/autonomy bold", chat=STRANGER_CHAT))))
    assert worker.system.autonomy.current().name == "balanced"
    assert deployment.ledger.read(COMMAND_TASK) == []
    assert deployment.bot.sent() == []


def test_another_container_adopts_the_recorded_autonomy(deployment):
    first = deployment.worker()
    first.handle(batch(telegram_record(text_update("/autonomy cautious"))))
    second = deployment.worker()
    assert second.system.autonomy.current().name == "balanced"
    second.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    assert second.system.autonomy.current().name == "cautious"
    second.handle(batch(telegram_record(text_update("/autonomy bold", update_id=5))))
    first.handle(batch(record({"kind": "tick"}, "m-tick-2", kind="tick")))
    assert first.system.autonomy.current().name == "bold"


def test_an_agent_lowering_survives_a_cold_start(deployment, monkeypatch):
    worker = deployment.worker()
    tick = worker.system.runtime.tick

    def lowering_tick():
        worker.system.autonomy.lower("cautious")
        return tick()

    monkeypatch.setattr(worker.system.runtime, "tick", lowering_tick)
    worker.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    (change,) = operator_entries(deployment.ledger, EntryKind.POLICY)
    assert change == {"autonomy": "cautious", "previous": "balanced", "by": "set_autonomy"}
    cold = deployment.worker()
    cold.handle(batch(record({"kind": "tick"}, "m-tick-2", kind="tick")))
    assert cold.system.autonomy.current().name == "cautious"


def test_a_cold_start_reads_the_operator_task_back_not_from_the_start(deployment, monkeypatch):
    ledger = deployment.ledger
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "bold", "by": "x"})
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "cautious", "by": "x"})
    for i in range(200):
        last = ledger.append(COMMAND_TASK, EntryKind.MESSAGE, {"filler": i})
    ledger.close_task(COMMAND_TASK, last.seq)
    read = ledger.read
    full_reads = []

    def spy(task_id, after_seq=0):
        if task_id == COMMAND_TASK and after_seq == 0:
            full_reads.append(task_id)
        return read(task_id, after_seq)

    monkeypatch.setattr(ledger, "read", spy)
    cold = deployment.worker()
    cold.handle(batch(record({"kind": "tick"}, "m-tick", kind="tick")))
    assert cold.system.autonomy.current().name == "cautious"
    assert full_reads == []
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "bold", "by": "x"})
    cold.handle(batch(record({"kind": "tick"}, "m-tick-2", kind="tick")))
    assert cold.system.autonomy.current().name == "bold"


def test_status_lists_autonomy_and_open_incidents(deployment):
    worker = deployment.worker()
    worker.handle(batch(telegram_record(text_update("/status"))))
    (empty,) = deployment.bot.sent()
    assert "Autonomy: balanced" in empty["text"]
    assert "Open incidents: 0" in empty["text"]
    worker.handle(batch(alarm_record()))
    worker.handle(batch(telegram_record(text_update("/status", update_id=7))))
    assert "Open incidents: 1" in deployment.bot.sent()[-1]["text"]


def test_operator_commands_never_reach_the_runtime(deployment, monkeypatch):
    worker = deployment.worker()

    def refuse(message):
        raise AssertionError("operator commands must not be submitted")

    monkeypatch.setattr(worker.system.runtime, "submit", refuse)
    result = worker.handle(
        batch(
            telegram_record(text_update("/status"), "m-1"),
            telegram_record(text_update("/autonomy bold", update_id=2), "m-2"),
        )
    )
    assert result == {"batchItemFailures": []}


def test_build_worker_wires_the_configured_stores_once(deployment):
    worker = deployment.worker()
    assert isinstance(worker, Worker)
    assert sorted(deployment.built) == [
        "checkpointer:checkpoints:checkpoints-bucket",
        "knowledge:knowledge",
        "leases:leases",
        "ledger:ledger",
    ]
    assert deployment.secret_reads == [(SECRET_ARN, "us-east-1")]
    worker.handle(batch(alarm_record(), telegram_record(text_update("/status"))))
    assert deployment.secret_reads == [(SECRET_ARN, "us-east-1")]


def test_build_worker_names_every_missing_variable(deployment):
    env = {k: v for k, v in ENV.items() if k not in ("LEDGER_TABLE", "TELEGRAM_SECRET_ARN")}
    with pytest.raises(ValueError, match="LEDGER_TABLE, TELEGRAM_SECRET_ARN"):
        build_worker(env, factories=deployment.factories())


def test_model_ids_from_the_environment_override_the_config(deployment):
    seen = {}
    factories = deployment.factories()
    models = factories.models

    def capture(ids, region):
        seen.update(ids)
        return models(ids, region)

    env = {**ENV, "MODEL_IDS": dumps({"commander": "amazon.nova-pro-v1:0"})}
    build_worker(env, factories=Factories(**{**vars(factories), "models": capture}))
    assert seen["commander"] == "amazon.nova-pro-v1:0"
    assert seen["skeptic"] == "amazon.nova-micro-v1:0"


@pytest.mark.parametrize(
    "secret",
    [
        "not json",
        dumps(["list"]),
        dumps({"token": TOKEN, "secret": SECRET}),
        dumps({"token": TOKEN, "secret": SECRET, "chats": {"-5": "on-call"}}),
        dumps({"token": TOKEN, "secret": SECRET, "chats": {"1": ""}}),
        dumps({"token": TOKEN, "secret": SECRET, "chats": {"1": 7}}),
        dumps({"token": TOKEN, "chats": {"1": "on-call"}}),
    ],
)
def test_malformed_telegram_secret_is_reported_without_its_value(deployment, secret):
    factories = Factories(**{**vars(deployment.factories()), "secret": lambda arn, r: secret})
    with pytest.raises(ValueError) as raised:
        build_worker(ENV, factories=factories)
    assert TOKEN not in str(raised.value)
    assert SECRET not in str(raised.value)
    assert raised.value.__context__ is None


def test_handler_builds_one_worker_per_container(monkeypatch, deployment):
    built = []

    def build(env):
        built.append(env)
        return deployment.worker()

    monkeypatch.setattr(worker_module, "build_worker", build)
    worker_module._container_worker.cache_clear()
    try:
        assert handler(batch(alarm_record("m-1")), None) == {"batchItemFailures": []}
        assert handler(batch(telegram_record(text_update("/status"))), None) == {
            "batchItemFailures": []
        }
    finally:
        worker_module._container_worker.cache_clear()
    assert len(built) == 1


def working_claim(deployment, age):
    deployment.ledger.append(
        f"slo:{SLO}",
        EntryKind.POLICY,
        {"task": "inc-stuck", "epoch": 1, "at": deployment.clock.now - age},
        dedupe_key="epoch:1",
    )
    deployment.ledger.append(
        "inc-stuck",
        EntryKind.TASK_STATE,
        {"state": TaskState.WORKING.value, "at": deployment.clock.now - age},
        dedupe_key="state:inc-stuck:0",
    )


def test_an_alarm_joins_an_incident_working_for_less_than_stale_after(deployment):
    worker = deployment.worker()
    working_claim(deployment, age=worker.system.runtime.stale_after - 1)
    worker.handle(batch(alarm_record()))
    assert deployment.ledger.find(f"slo:{SLO}", "epoch:2") is None
    assert deployment.ledger.find(incident_task(), "joined:eventbridge:evt-1") is not None


def test_an_alarm_pages_past_an_incident_stuck_working_beyond_stale_after(deployment):
    worker = deployment.worker()
    working_claim(deployment, age=worker.system.runtime.stale_after + 1)
    worker.handle(batch(alarm_record()))
    assert deployment.ledger.find(f"slo:{SLO}", "epoch:2").payload["task"] == incident_task()
    assert worker.system.runtime.state(incident_task()) is TaskState.INPUT_REQUIRED
    assert approval_buttons(deployment.bot)


def awaiting_incident(deployment, waited):
    worker = deployment.worker()
    worker.handle(batch(alarm_record("m-1")))
    assert worker.system.runtime.state(incident_task("fast")) is TaskState.INPUT_REQUIRED
    expiry = worker.system.runtime.timings.expire_after
    deployment.clock.now += expiry + worker_module.EXPIRY_MARGIN + waited
    sent = len(deployment.bot.sent())
    worker.handle(batch(alarm_record("m-2", burn="slow", event_id="evt-2")))
    return worker, sent


def test_an_alarm_joins_an_approval_wait_younger_than_expiry_and_margin(deployment):
    awaiting_incident(deployment, waited=-1)
    assert deployment.ledger.find(incident_task("fast"), "msg:eventbridge:evt-2") is not None
    assert deployment.ledger.find(f"slo:{SLO}", "epoch:2") is None


def test_an_alarm_pages_past_an_approval_wait_older_than_expiry_and_margin(deployment):
    worker, sent = awaiting_incident(deployment, waited=1)
    assert deployment.ledger.find(f"slo:{SLO}", "epoch:2").payload["task"] == incident_task("slow")
    assert worker.system.runtime.state(incident_task("slow")) is not None
    assert deployment.ledger.find(incident_task("fast"), "msg:eventbridge:evt-2") is None
    assert len(deployment.bot.sent()) > sent


QUEUE_ARN = "arn:aws:sqs:us-east-1:123456789012:IncidentAgent-Work"
QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/123456789012/IncidentAgent-Work"


def failing_record(message_id="m-1"):
    return alarm_record(message_id) | {
        "receiptHandle": f"rh-{message_id}",
        "eventSourceARN": QUEUE_ARN,
    }


def failing_worker(deployment):
    view = MissingWinnerLedger(deployment.ledger)
    factories = Factories(**{**vars(deployment.factories()), "ledger": lambda table: view})
    return build_worker(ENV, factories=factories)


def test_a_failed_record_is_made_visible_again_in_a_minute(deployment):
    worker = failing_worker(deployment)
    result = worker.handle(batch(failing_record()))
    assert result == {"batchItemFailures": [{"itemIdentifier": "m-1"}]}
    assert deployment.queue_regions == ["us-east-1"]
    assert deployment.queue.changes == [
        {"QueueUrl": QUEUE_URL, "ReceiptHandle": "rh-m-1", "VisibilityTimeout": 60}
    ]


def test_a_failed_visibility_change_is_logged_and_the_failure_still_reported(deployment, caplog):
    deployment.queue.failing = True
    worker = failing_worker(deployment)
    result = worker.handle(batch(failing_record()))
    assert result == {"batchItemFailures": [{"itemIdentifier": "m-1"}]}
    assert "visibility of m-1 not shortened" in caplog.text


def test_records_that_succeed_keep_their_visibility(deployment):
    worker = deployment.worker()
    worker.handle(batch(failing_record()))
    assert deployment.queue.changes == []


def test_the_worker_scans_as_many_tasks_as_the_incident_views():
    assert worker_module.SCAN_LIMIT is incidents_module.SCAN_LIMIT
    assert "SCAN_LIMIT = " not in Path(worker_module.__file__).read_text()
