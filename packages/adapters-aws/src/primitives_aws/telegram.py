"""A Telegram bot as a chat Port: the door through which bound humans approve, reject and steer.

Inbound, Telegram webhook updates are authenticated by the secret token header and turned
into Messages only when they come from a private chat bound to a human actor; the sender of
every Message is that bound actor name, never anything the update says about itself.
Outbound, approval requests are sent with Approve/Reject buttons and everything else as
plain text, so no parse mode has to be escaped.

Button callback data carries a digest of the request id instead of the id itself: request
ids are unbounded, Telegram callback data is limited to 64 bytes, and a fixed-size reference
lets the parser accept exactly one shape.
"""

from base64 import urlsafe_b64encode
from collections.abc import Callable, Mapping
from hashlib import sha256
from hmac import compare_digest
from json import dumps, loads
from re import ASCII
from re import compile as pattern
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from primitives.messages import (
    APPROVAL_PREFIX,
    Act,
    DataPart,
    Message,
    TextPart,
    message_id,
    new_message,
)

SECRET_HEADER = "x-telegram-bot-api-secret-token"
SYSTEM = "system"
COMMAND_TASK = "operator"
SOURCE = "telegram"
API_URL = "https://api.telegram.org"
TEXT_LIMIT = 4096
SEND_TIMEOUT = 10.0

_TOKEN = pattern(r"\d{1,20}:[A-Za-z0-9_-]{1,128}", ASCII)
_SECRET = pattern(r"[A-Za-z0-9_-]{1,256}", ASCII)
_CALLBACK = pattern(r"(approve|reject):([A-Za-z0-9_-]{43})", ASCII)
_COMMAND = pattern(
    r"/(status|autonomy)(?:@[A-Za-z0-9_]{1,64})?(?: ([a-z][a-z0-9_-]{0,31}))?", ASCII
)
_ACTIONS = {"approve": Act.APPROVE, "reject": Act.REJECT}
_RELAYED = (
    "forward_origin",
    "forward_from",
    "forward_from_chat",
    "forward_sender_name",
    "via_bot",
    "is_automatic_forward",
)

BotCall = Callable[[str, dict[str, Any]], Any]
RequestLookup = Callable[[str], Message | None]


class TelegramSendError(Exception):
    """A Bot API call that failed, described by its method and a sanitized reason only.

    It never carries the request URL, the bot token, the payload or the original exception,
    so it is safe to log and to propagate across retries.
    """

    def __init__(self, method: str, detail: str) -> None:
        """Describe a failed call of method with a detail free of secrets."""
        super().__init__(f"Telegram {method} failed: {detail}")
        self.method = method
        self.detail = detail


def button_reference(request_id: str) -> str:
    """The fixed-size reference to a request id carried in button callback data.

    It is the unpadded URL-safe base64 SHA-256 digest of the id: 43 characters, so
    `approve:<reference>` and `reject:<reference>` always fit Telegram's 64-byte limit.
    """
    digest = sha256(request_id.encode()).digest()
    return urlsafe_b64encode(digest).decode().rstrip("=")


def http_sender(token: str, timeout: float = SEND_TIMEOUT) -> BotCall:
    """A sender that POSTs a Bot API method call as JSON and returns the decoded reply.

    Each call is bounded by timeout seconds. An HTTP, transport or timeout failure raises
    TelegramSendError naming only the method and the status or failure kind; the original
    exception, whose URL holds the token, is dropped rather than chained.
    """

    def send(method: str, payload: dict[str, Any]) -> Any:
        request = Request(
            f"{API_URL}/bot{token}/{method}",
            data=dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return loads(response.read())
        except HTTPError as error:
            detail = f"HTTP {error.code}"
            error.close()
        except OSError as error:
            detail = _failure_kind(error)
        raise TelegramSendError(method, detail)

    return send


class TelegramPort:
    """Chat Port over one Telegram bot, bound to the humans allowed to speak through it.

    bindings maps a private chat id to the human actor name that chat speaks for. A token
    not shaped like a Bot API token, a secret Telegram would not accept, or a binding that
    is not a positive private chat id to a non-empty name raises ValueError. send performs one Bot
    API call given the method and payload; it defaults to HTTPS with a timeout.
    """

    def __init__(
        self,
        token: str,
        secret: str,
        bindings: Mapping[int, str],
        send: BotCall | None = None,
    ) -> None:
        """Speak as the bot token, verify webhooks by secret, admit only bindings' chats."""
        if not isinstance(token, str) or _TOKEN.fullmatch(token) is None:
            raise ValueError("token is not a Telegram bot token")
        if not isinstance(secret, str) or _SECRET.fullmatch(secret) is None:
            raise ValueError("secret must be 1-256 characters of A-Z, a-z, 0-9, _ and -")
        for chat, human in bindings.items():
            if type(chat) is not int or chat <= 0:
                raise ValueError(f"chat id {chat!r} must be a positive integer")
            if not isinstance(human, str) or not human.strip():
                raise ValueError(f"chat {chat} must be bound to a non-empty actor name")
        self._secret = secret.encode()
        self._bindings = dict(bindings)
        self._send = send if send is not None else http_sender(token)

    def verify(self, headers: Any) -> bool:
        """Whether a webhook request carries this bot's secret token header.

        Header names match in any case; a missing, repeated, non-string or
        non-ASCII header fails rather than raising. The
        value is compared in constant time.
        """
        if not isinstance(headers, Mapping):
            return False
        values = [
            value
            for name, value in headers.items()
            if isinstance(name, str) and name.lower() == SECRET_HEADER
        ]
        if len(values) != 1 or not isinstance(values[0], str) or not values[0].isascii():
            return False
        return compare_digest(values[0].encode(), self._secret)

    def to_message(self, update: Any, *, task_lookup: RequestLookup) -> Message | None:
        """The Message a webhook update stands for, or None when it stands for nothing.

        Only updates from a bound private chat, sent by that chat's own user, count. An
        Approve or Reject button press answers the pending request task_lookup resolves its
        reference to, and only when that request is addressed to the bound human. The text
        commands `/status` and `/autonomy <profile>` become requests to the system on the
        operator task, the profile left for the system to validate. The message id derives
        from the update id, so Telegram's webhook retries deduplicate.
        """
        if not isinstance(update, Mapping):
            return None
        update_id = update.get("update_id")
        if type(update_id) is not int or update_id < 0:
            return None
        source_id = message_id(SOURCE, str(update_id))
        callback = update.get("callback_query")
        if isinstance(callback, Mapping):
            return self._answer(callback, source_id, task_lookup)
        text = update.get("message")
        if isinstance(text, Mapping):
            return self._command(text, source_id)
        return None

    def deliver(self, message: Message) -> None:
        """Send message to every chat bound to its recipient; unbound recipients get nothing.

        An approval request is sent with Approve and Reject buttons; any other message is
        sent as plain text. Text is cut to Telegram's limit of 4096 UTF-16 code units. Every
        chat is attempted; if any send failed, one TelegramSendError then names the failed
        chats with sanitized reasons.
        """
        chats = [chat for chat, human in self._bindings.items() if human == message.recipient]
        if not chats:
            return
        payload: dict[str, Any] = {"text": _render(message)}
        if message.act is Act.REQUEST and message.id.startswith(APPROVAL_PREFIX):
            reference = button_reference(message.id)
            payload["reply_markup"] = {
                "inline_keyboard": [
                    [
                        {"text": "Approve", "callback_data": f"approve:{reference}"},
                        {"text": "Reject", "callback_data": f"reject:{reference}"},
                    ]
                ]
            }
        failures: list[str] = []
        for chat in chats:
            try:
                self._send("sendMessage", {"chat_id": chat, **payload})
            except TelegramSendError as error:
                failures.append(f"chat {chat}: {error.detail}")
            except Exception as error:
                failures.append(f"chat {chat}: {_failure_kind(error)}")
        if failures:
            raise TelegramSendError("sendMessage", "; ".join(failures))

    def acknowledge(self, update: Any) -> None:
        """Answer the callback query an update carries, so the chat stops showing progress.

        Telegram refuses answers to queries that are too old, so callers answer as soon as an
        update is authenticated rather than after acting on it. Updates without a callback
        query need no answer. A failed call raises TelegramSendError with a sanitized reason.
        The error is raised after the except block rather than inside it, so it carries no
        __context__: the sender's original exception, which may hold the request URL and so
        the bot token, never travels with it into logs or retries.
        """
        callback = update.get("callback_query") if isinstance(update, Mapping) else None
        query_id = callback.get("id") if isinstance(callback, Mapping) else None
        if not isinstance(query_id, str) or not query_id:
            return
        try:
            self._send("answerCallbackQuery", {"callback_query_id": query_id})
        except TelegramSendError:
            raise
        except Exception as error:
            detail = _failure_kind(error)
        else:
            return
        raise TelegramSendError("answerCallbackQuery", detail)

    def _human(self, sender: Any, chat: Any) -> str | None:
        """The actor a private bound chat speaks for, None unless its own user sent this."""
        if not isinstance(sender, Mapping) or not isinstance(chat, Mapping):
            return None
        chat_id, user_id = chat.get("id"), sender.get("id")
        if type(chat_id) is not int or type(user_id) is not int or chat_id != user_id:
            return None
        return self._bindings.get(chat_id)

    def _answer(
        self, callback: Mapping[str, Any], source_id: str, task_lookup: RequestLookup
    ) -> Message | None:
        """The approve or reject a button press stands for."""
        origin = callback.get("message")
        if not isinstance(origin, Mapping) or _relayed(origin):
            return None
        human = self._human(callback.get("from"), origin.get("chat"))
        data = callback.get("data")
        if human is None or not isinstance(data, str):
            return None
        parsed = _CALLBACK.fullmatch(data)
        if parsed is None:
            return None
        request = task_lookup(parsed.group(2))
        if request is None or request.recipient != human:
            return None
        return new_message(
            id=source_id,
            task_id=request.task_id,
            sender=human,
            recipient=request.sender,
            act=_ACTIONS[parsed.group(1)],
            in_reply_to=request.id,
        )

    def _command(self, text_message: Mapping[str, Any], source_id: str) -> Message | None:
        """The operator request a text command stands for; forwarded or relayed text is not."""
        if _relayed(text_message):
            return None
        human = self._human(text_message.get("from"), text_message.get("chat"))
        text = text_message.get("text")
        if human is None or not isinstance(text, str):
            return None
        parsed = _COMMAND.fullmatch(text.strip())
        if parsed is None:
            return None
        command, profile = parsed.groups()
        if (command == "autonomy") == (profile is None):
            return None
        data = {"command": command} if profile is None else {"command": command, "profile": profile}
        return new_message(
            id=source_id,
            task_id=COMMAND_TASK,
            sender=human,
            recipient=SYSTEM,
            act=Act.REQUEST,
            parts=(DataPart(data=data),),
        )


def _render(message: Message) -> str:
    """Plain text for a message: an approval request as a question, else header, text, data.

    A gateway approval request (data naming a capability and the policy decision) reads as
    what is asked, on what, at which risk and which rule sent it to a human; any other
    message keeps the generic form of a header, its text parts and its data as JSON lines.
    """
    approval = next(
        (
            part.data
            for part in message.parts
            if isinstance(part, DataPart) and {"capability", "decision"} <= part.data.keys()
        ),
        None,
    )
    if message.act is Act.REQUEST and approval is not None:
        return _clip(_render_approval(message, approval))
    lines = [f"[{message.task_id}] {message.act.value} from {message.sender}"]
    for part in message.parts:
        if isinstance(part, TextPart):
            lines.append(part.text)
        elif isinstance(part, DataPart):
            lines.extend(f"{key}: {dumps(value, default=str)}" for key, value in part.data.items())
    return _clip("\n".join(lines))


def _render_approval(message: Message, data: Mapping[str, Any]) -> str:
    """An approval request as a short question a person on call can answer at a glance."""
    args = data.get("args") if isinstance(data.get("args"), Mapping) else {}
    decision = data.get("decision") if isinstance(data.get("decision"), Mapping) else {}
    target = str(args.get("service", "-"))
    extra = ", ".join(f"{key} {value}" for key, value in args.items() if key != "service")
    lines = [
        f"Approval needed: {message.sender} wants to run {data['capability']}",
        f"Target: {target} ({extra})" if extra else f"Target: {target}",
    ]
    assessment = decision.get("assessment")
    if isinstance(assessment, Mapping):
        lines.append(
            f"Risk: {assessment.get('level', '?')} (likelihood {assessment.get('likelihood', '?')}"
            f", severity {assessment.get('severity', '?')}, score {assessment.get('score', '?')})"
        )
    rule = str(decision.get("rule") or decision.get("reason") or "")
    parts = rule.split(":")
    if len(parts) == 3 and parts[0] == "profile":
        lines.append(f"Why you: autonomy profile {parts[1]} asks a human for {parts[2]} risk")
    elif rule:
        lines.append(f"Why you: {rule}")
    lines.append(f"Incident: {message.task_id}")
    return "\n".join(lines)


def _clip(text: str) -> str:
    """text cut to TEXT_LIMIT UTF-16 code units, never splitting a surrogate pair."""
    units = text.encode("utf-16-le", "surrogatepass")
    if len(units) <= 2 * TEXT_LIMIT:
        return text
    return units[: 2 * TEXT_LIMIT].decode("utf-16-le", "ignore")


def _relayed(message: Mapping[str, Any]) -> bool:
    """Whether a Telegram message was forwarded or sent via a bot rather than typed."""
    return any(key in message for key in _RELAYED)


def _failure_kind(error: BaseException) -> str:
    """A failure described by exception class names only, never by their messages."""
    reason = getattr(error, "reason", None)
    if isinstance(reason, BaseException):
        return f"{type(error).__name__}({type(reason).__name__})"
    return type(error).__name__
