from email.message import Message as Headers
from urllib.error import HTTPError, URLError

import pytest
from primitives.messages import (
    Act,
    DataPart,
    TextPart,
    data_of,
    new_message,
    reserved_id,
)
from primitives_aws.telegram import (
    COMMAND_TASK,
    SYSTEM,
    TelegramPort,
    TelegramSendError,
    button_reference,
    http_sender,
)

TOKEN = "123456:ABC-def_ghi"
SECRET = "s3cr3t-Token_value"
ALICE_CHAT = 1001
BOB_CHAT = 1002
STRANGER_CHAT = 6666
BINDINGS = {ALICE_CHAT: "on-call", BOB_CHAT: "secondary"}

REQUEST = new_message(
    id="approval:remediator:eventbridge:c4c1c1c9-6542-e61b-6ef0-8c4d36933a92:0",
    task_id="inc-checkout-availability-fast-burn-2026-12-01T10:00:00.000+0000",
    sender="remediator",
    recipient="on-call",
    act=Act.REQUEST,
    parts=(
        DataPart(
            data={
                "call_id": "remediator:eventbridge:c4c1c1c9:0",
                "capability": "rollback",
                "args": {"service": "orders"},
                "decision": {"outcome": "require_approval", "reason": "risk 4 > 3"},
            }
        ),
    ),
)


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, method, payload):
        self.calls.append((method, payload))
        return {"ok": True}


def _port(send=None):
    return TelegramPort(TOKEN, SECRET, BINDINGS, send=send or Recorder())


def _lookup(requests=(REQUEST,)):
    table = {button_reference(request.id): request for request in requests}
    return table.get


def _no_lookup(reference):
    raise AssertionError("lookup must not be called")


def _callback(data, chat=ALICE_CHAT, sender=None, update_id=500):
    return {
        "update_id": update_id,
        "callback_query": {
            "id": "4382bfdwdsb323b2d9",
            "from": {"id": chat if sender is None else sender, "is_bot": False},
            "message": {"message_id": 77, "chat": {"id": chat, "type": "private"}},
            "chat_instance": "-123",
            "data": data,
        },
    }


def _text(text, chat=ALICE_CHAT, sender=None, update_id=600):
    return {
        "update_id": update_id,
        "message": {
            "message_id": 12,
            "from": {"id": chat if sender is None else sender, "is_bot": False},
            "chat": {"id": chat, "type": "private"},
            "date": 1_800_000_000,
            "text": text,
        },
    }


def test_rejects_blank_secret_and_malformed_token():
    with pytest.raises(ValueError):
        TelegramPort(TOKEN, "", BINDINGS, send=Recorder())
    with pytest.raises(ValueError):
        TelegramPort("bad/token?x=1", SECRET, BINDINGS, send=Recorder())
    with pytest.raises(ValueError):
        TelegramPort(TOKEN, "spaces are not allowed", BINDINGS, send=Recorder())


def test_rejects_malformed_bindings():
    with pytest.raises(ValueError):
        TelegramPort(TOKEN, SECRET, {"1001": "on-call"}, send=Recorder())
    with pytest.raises(ValueError):
        TelegramPort(TOKEN, SECRET, {True: "on-call"}, send=Recorder())
    with pytest.raises(ValueError):
        TelegramPort(TOKEN, SECRET, {1001: ""}, send=Recorder())


def test_verify_accepts_the_secret_header_in_any_case():
    port = _port()

    assert port.verify({"X-Telegram-Bot-Api-Secret-Token": SECRET})
    assert port.verify({"x-telegram-bot-api-secret-token": SECRET})
    assert port.verify(
        {"content-type": "application/json", "X-TELEGRAM-BOT-API-SECRET-TOKEN": SECRET}
    )


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"content-type": "application/json"},
        {"X-Telegram-Bot-Api-Secret-Token": ""},
        {"X-Telegram-Bot-Api-Secret-Token": "wrong"},
        {"X-Telegram-Bot-Api-Secret-Token": SECRET + "x"},
        {"X-Telegram-Bot-Api-Secret-Token": SECRET[:-1]},
        {"X-Telegram-Bot-Api-Secret-Token": "sécret"},
        {"X-Telegram-Bot-Api-Secret-Token": None},
        {"X-Telegram-Bot-Api-Secret-Token": [SECRET]},
        {"x-telegram-bot-api-secret-token": SECRET, "X-Telegram-Bot-Api-Secret-Token": "forged"},
    ],
)
def test_verify_rejects_forged_or_missing_secrets(headers):
    assert not _port().verify(headers)


def test_verify_rejects_non_mapping_headers():
    assert not _port().verify(None)


def test_approve_button_becomes_the_bound_humans_approval():
    update = _callback(f"approve:{button_reference(REQUEST.id)}")

    message = _port().to_message(update, task_lookup=_lookup())

    assert message is not None
    assert message.act is Act.APPROVE
    assert message.sender == "on-call"
    assert message.recipient == REQUEST.sender
    assert message.task_id == REQUEST.task_id
    assert message.in_reply_to == REQUEST.id
    assert message.id == "telegram:500"
    assert not reserved_id(message.id)


def test_reject_button_becomes_a_rejection():
    update = _callback(f"reject:{button_reference(REQUEST.id)}")

    message = _port().to_message(update, task_lookup=_lookup())

    assert message is not None
    assert message.act is Act.REJECT
    assert message.in_reply_to == REQUEST.id


def test_message_ids_derive_from_the_update_id_so_retries_dedupe():
    update = _callback(f"approve:{button_reference(REQUEST.id)}", update_id=901)
    port = _port()

    first = port.to_message(update, task_lookup=_lookup())
    second = port.to_message(update, task_lookup=_lookup())

    assert first == second
    assert first is not None and first.id == "telegram:901"


def test_unknown_chat_never_becomes_a_message():
    port = _port()
    reference = button_reference(REQUEST.id)

    assert (
        port.to_message(
            _callback(f"approve:{reference}", chat=STRANGER_CHAT), task_lookup=_no_lookup
        )
        is None
    )
    assert port.to_message(_text("/status", chat=STRANGER_CHAT), task_lookup=_no_lookup) is None
    assert (
        port.to_message(_text("/autonomy bold", chat=STRANGER_CHAT), task_lookup=_no_lookup) is None
    )


def test_bound_chat_with_a_different_sender_is_refused():
    reference = button_reference(REQUEST.id)
    port = _port()

    assert (
        port.to_message(
            _callback(f"approve:{reference}", sender=STRANGER_CHAT), task_lookup=_no_lookup
        )
        is None
    )
    assert (
        port.to_message(_text("/autonomy bold", sender=STRANGER_CHAT), task_lookup=_no_lookup)
        is None
    )


def test_human_cannot_answer_a_request_addressed_to_someone_else():
    update = _callback(f"approve:{button_reference(REQUEST.id)}", chat=BOB_CHAT)

    assert _port().to_message(update, task_lookup=_lookup()) is None


def test_unknown_request_reference_is_ignored():
    update = _callback(f"approve:{button_reference('approval:other')}")

    assert _port().to_message(update, task_lookup=_lookup()) is None


@pytest.mark.parametrize(
    "data",
    [
        "",
        "approve",
        "approve:",
        "APPROVE:" + "a" * 43,
        "maybe:" + "a" * 43,
        "approve:" + "a" * 42,
        "approve:" + "a" * 44,
        "approve:" + "a" * 42 + "!",
        "approve:" + "a" * 43 + "\n",
        " approve:" + "a" * 43,
        "approve:approval:remediator:x:0",
        "reject:approve:" + "a" * 43,
        None,
        42,
    ],
)
def test_callback_data_is_parsed_strictly(data):
    update = _callback(data)

    assert _port().to_message(update, task_lookup=_no_lookup) is None


def test_sender_is_never_derived_from_message_text():
    update = _callback(f"approve:{button_reference(REQUEST.id)}")
    update["callback_query"]["from"]["username"] = "secondary"
    update["callback_query"]["from"]["first_name"] = "secondary"

    message = _port().to_message(update, task_lookup=_lookup())

    assert message is not None and message.sender == "on-call"


def test_status_command_becomes_a_request_to_the_system():
    message = _port().to_message(_text("/status"), task_lookup=_no_lookup)

    assert message is not None
    assert message.act is Act.REQUEST
    assert message.sender == "on-call"
    assert message.recipient == SYSTEM
    assert message.task_id == COMMAND_TASK
    assert message.id == "telegram:600"
    assert data_of(message) == {"command": "status"}


def test_autonomy_command_carries_the_profile():
    message = _port().to_message(_text("/autonomy bold"), task_lookup=_no_lookup)

    assert message is not None
    assert message.act is Act.REQUEST
    assert message.sender == "on-call"
    assert data_of(message) == {"command": "autonomy", "profile": "bold"}


def test_commands_addressed_to_the_bot_by_name_are_accepted():
    message = _port().to_message(_text("/autonomy@incident_bot cautious"), task_lookup=_no_lookup)

    assert message is not None
    assert data_of(message) == {"command": "autonomy", "profile": "cautious"}


@pytest.mark.parametrize(
    "text",
    [
        "hello",
        "/approve",
        "/status now",
        "/autonomy",
        "/autonomy bold extra",
        "/autonomy BOLD",
        "/autonomy " + "a" * 40,
        "/autonomy b@ld",
        "status",
        "",
    ],
)
def test_other_texts_are_ignored(text):
    assert _port().to_message(_text(text), task_lookup=_no_lookup) is None


@pytest.mark.parametrize(
    "update",
    [
        {},
        {"update_id": "1", "message": _text("/status")["message"]},
        {"update_id": True, "message": _text("/status")["message"]},
        {"update_id": -1, "message": _text("/status")["message"]},
        {"update_id": 5},
        {"update_id": 5, "edited_message": _text("/status")["message"]},
        {"update_id": 5, "message": "not-a-mapping"},
        {"update_id": 5, "message": {"chat": {"id": ALICE_CHAT}, "text": "/status"}},
        {
            "update_id": 5,
            "message": {
                "from": {"id": ALICE_CHAT},
                "chat": {"id": str(ALICE_CHAT)},
                "text": "/status",
            },
        },
        {
            "update_id": 5,
            "callback_query": {"from": {"id": ALICE_CHAT}, "data": "approve:" + "a" * 43},
        },
    ],
)
def test_malformed_updates_are_ignored(update):
    assert _port().to_message(update, task_lookup=_no_lookup) is None


def test_button_reference_fits_telegram_callback_limit():
    long_id = "approval:" + "x" * 500

    for action in ("approve", "reject"):
        assert len(f"{action}:{button_reference(long_id)}".encode()) <= 64
    assert button_reference(long_id) == button_reference(long_id)
    assert button_reference(long_id) != button_reference(long_id + "y")


def test_deliver_renders_approval_requests_with_buttons():
    recorder = Recorder()

    _port(recorder).deliver(REQUEST)

    assert len(recorder.calls) == 1
    method, payload = recorder.calls[0]
    assert method == "sendMessage"
    assert payload["chat_id"] == ALICE_CHAT
    assert "parse_mode" not in payload
    assert "rollback" in payload["text"]
    assert REQUEST.task_id in payload["text"]
    buttons = payload["reply_markup"]["inline_keyboard"][0]
    reference = button_reference(REQUEST.id)
    assert [b["callback_data"] for b in buttons] == [f"approve:{reference}", f"reject:{reference}"]
    assert all(len(b["callback_data"].encode()) <= 64 for b in buttons)


def test_approval_requests_read_as_a_plain_question():
    recorder = Recorder()
    request = new_message(
        id="approval:remediator:x:0",
        task_id=REQUEST.task_id,
        sender="remediator",
        recipient="on-call",
        act=Act.REQUEST,
        parts=(
            DataPart(
                data={
                    "call_id": "remediator:x:0",
                    "capability": "set_concurrency",
                    "args": {"service": "orders", "value": 300},
                    "decision": {
                        "capability": "set_concurrency",
                        "outcome": "require-approval",
                        "assessment": {
                            "likelihood": "B",
                            "severity": 3,
                            "score": 6,
                            "level": "medium",
                        },
                        "rule": "profile:cautious:medium",
                    },
                }
            ),
        ),
    )

    _port(recorder).deliver(request)

    text = recorder.calls[0][1]["text"]
    assert text.splitlines()[0] == "Approval needed: remediator wants to run set_concurrency"
    assert "Target: orders (value 300)" in text
    assert "Risk: medium (likelihood B, severity 3, score 6)" in text
    assert "Why you: autonomy profile cautious asks a human for medium risk" in text
    assert f"Incident: {REQUEST.task_id}" in text
    assert "call_id" not in text and "{" not in text


def test_delivered_buttons_round_trip_into_replies():
    recorder = Recorder()
    port = _port(recorder)
    port.deliver(REQUEST)
    approve, reject = recorder.calls[0][1]["reply_markup"]["inline_keyboard"][0]

    approval = port.to_message(_callback(approve["callback_data"]), task_lookup=_lookup())
    rejection = port.to_message(
        _callback(reject["callback_data"], update_id=501), task_lookup=_lookup()
    )

    assert approval is not None and approval.act is Act.APPROVE
    assert rejection is not None and rejection.act is Act.REJECT


def test_deliver_sends_informs_as_plain_text():
    recorder = Recorder()
    notice = new_message(
        id="notify:remediator:x:0",
        task_id="inc-1",
        sender="remediator",
        recipient="secondary",
        act=Act.INFORM,
        parts=(
            TextPart(text="flag <b>cleared</b> & *done*"),
            DataPart(data={"capability": "set_flag"}),
        ),
    )

    _port(recorder).deliver(notice)

    assert len(recorder.calls) == 1
    method, payload = recorder.calls[0]
    assert method == "sendMessage"
    assert payload["chat_id"] == BOB_CHAT
    assert "reply_markup" not in payload
    assert "parse_mode" not in payload
    assert "flag <b>cleared</b> & *done*" in payload["text"]
    assert "set_flag" in payload["text"]


def test_deliver_reaches_every_chat_bound_to_the_recipient():
    recorder = Recorder()
    port = TelegramPort(TOKEN, SECRET, {1: "on-call", 2: "on-call", 3: "other"}, send=recorder)

    port.deliver(REQUEST)

    assert sorted(payload["chat_id"] for _, payload in recorder.calls) == [1, 2]


def test_deliver_to_an_unbound_recipient_sends_nothing():
    recorder = Recorder()
    message = REQUEST.model_copy(update={"recipient": "nobody"})

    _port(recorder).deliver(message)

    assert recorder.calls == []


def test_deliver_truncates_text_to_telegram_limit():
    recorder = Recorder()
    notice = new_message(
        task_id="inc-1",
        sender="reporter",
        recipient="on-call",
        act=Act.INFORM,
        parts=(TextPart(text="x" * 10_000),),
    )

    _port(recorder).deliver(notice)

    assert len(recorder.calls[0][1]["text"]) <= 4096


@pytest.mark.parametrize("value", ["\ud800", "s\udcffcret", "sécret", "秘密", SECRET + "é"])
def test_verify_returns_false_for_hostile_header_values(value):
    assert _port().verify({"X-Telegram-Bot-Api-Secret-Token": value}) is False


FORWARD_MARKERS = {
    "forward_origin": {"type": "user", "date": 1, "sender_user": {"id": ALICE_CHAT}},
    "forward_from": {"id": ALICE_CHAT, "is_bot": False},
    "forward_from_chat": {"id": -100, "type": "channel"},
    "forward_sender_name": "Alice",
    "via_bot": {"id": 9, "is_bot": True},
    "is_automatic_forward": True,
}


@pytest.mark.parametrize("marker", sorted(FORWARD_MARKERS))
def test_forwarded_or_relayed_texts_never_become_commands(marker):
    for text in ("/status", "/autonomy bold"):
        update = _text(text)
        update["message"][marker] = FORWARD_MARKERS[marker]

        assert _port().to_message(update, task_lookup=_no_lookup) is None


@pytest.mark.parametrize("marker", sorted(FORWARD_MARKERS))
def test_buttons_on_forwarded_messages_are_ignored(marker):
    update = _callback(f"approve:{button_reference(REQUEST.id)}")
    update["callback_query"]["message"][marker] = FORWARD_MARKERS[marker]

    assert _port().to_message(update, task_lookup=_no_lookup) is None


def _assert_token_free(error):
    assert TOKEN not in str(error)
    assert TOKEN not in repr(error)
    assert TOKEN not in repr(vars(error))
    assert TOKEN not in repr(error.args)
    assert error.__cause__ is None
    assert error.__context__ is None


def test_http_sender_sanitizes_http_errors(monkeypatch):
    def refuse(request, timeout):
        raise HTTPError(request.full_url, 401, "Unauthorized", Headers(), None)

    monkeypatch.setattr("primitives_aws.telegram.urlopen", refuse)

    with pytest.raises(TelegramSendError) as raised:
        http_sender(TOKEN)("sendMessage", {"chat_id": 1, "text": "x"})

    assert raised.value.method == "sendMessage"
    assert "401" in str(raised.value)
    _assert_token_free(raised.value)


def test_http_sender_sanitizes_transport_errors(monkeypatch):
    def unreachable(request, timeout):
        raise URLError(f"unknown url type: {request.full_url}")

    monkeypatch.setattr("primitives_aws.telegram.urlopen", unreachable)

    with pytest.raises(TelegramSendError) as raised:
        http_sender(TOKEN)("sendMessage", {"chat_id": 1, "text": "x"})

    assert raised.value.method == "sendMessage"
    _assert_token_free(raised.value)


def test_http_sender_sanitizes_timeouts(monkeypatch):
    def slow(request, timeout):
        raise TimeoutError(f"timed out calling {request.full_url}")

    monkeypatch.setattr("primitives_aws.telegram.urlopen", slow)

    with pytest.raises(TelegramSendError) as raised:
        http_sender(TOKEN)("getMe", {})

    _assert_token_free(raised.value)


def test_deliver_attempts_every_chat_before_reporting_failures():
    attempted = []

    def flaky(method, payload):
        attempted.append(payload["chat_id"])
        if payload["chat_id"] in (1, 3):
            raise TelegramSendError(method, "HTTP 403")
        return {"ok": True}

    port = TelegramPort(TOKEN, SECRET, {1: "on-call", 2: "on-call", 3: "on-call"}, send=flaky)

    with pytest.raises(TelegramSendError) as raised:
        port.deliver(REQUEST)

    assert sorted(attempted) == [1, 2, 3]
    assert raised.value.method == "sendMessage"
    assert "1" in raised.value.detail and "3" in raised.value.detail
    assert raised.value.__context__ is None


def test_deliver_reports_unexpected_send_failures_without_their_text():
    def broken(method, payload):
        raise RuntimeError(f"boom with {TOKEN}")

    port = TelegramPort(TOKEN, SECRET, {1: "on-call"}, send=broken)

    with pytest.raises(TelegramSendError) as raised:
        port.deliver(REQUEST)

    _assert_token_free(raised.value)


def test_deliver_truncates_by_utf16_code_units_without_splitting_pairs():
    recorder = Recorder()
    notice = new_message(
        task_id="inc-1",
        sender="reporter",
        recipient="on-call",
        act=Act.INFORM,
        parts=(TextPart(text="\U0001f600" * 5000),),
    )

    _port(recorder).deliver(notice)

    text = recorder.calls[0][1]["text"]
    units = len(text.encode("utf-16-le")) // 2
    assert 4090 <= units <= 4096
    assert text.endswith("\U0001f600")


def test_acknowledge_answers_the_callback_query_of_an_update():
    send = Recorder()
    _port(send).acknowledge(_callback("approve:" + button_reference(REQUEST.id)))
    assert send.calls == [("answerCallbackQuery", {"callback_query_id": "4382bfdwdsb323b2d9"})]


@pytest.mark.parametrize(
    "update",
    [
        None,
        [],
        {"update_id": 1},
        {"update_id": 1, "message": {"text": "/status"}},
        {"update_id": 1, "callback_query": "x"},
        {"update_id": 1, "callback_query": {"id": ""}},
        {"update_id": 1, "callback_query": {"id": 42}},
    ],
)
def test_acknowledge_ignores_updates_without_a_callback_query(update):
    _port(_no_send).acknowledge(update)


def test_acknowledge_failure_is_sanitized():
    def broken(method, payload):
        raise RuntimeError(f"https://api.telegram.org/bot{TOKEN}/{method}")

    with pytest.raises(TelegramSendError) as raised:
        _port(broken).acknowledge(_callback("reject:" + button_reference(REQUEST.id)))
    assert TOKEN not in str(raised.value)
    assert raised.value.method == "answerCallbackQuery"


def _no_send(method, payload):
    raise AssertionError("nothing must be sent")
