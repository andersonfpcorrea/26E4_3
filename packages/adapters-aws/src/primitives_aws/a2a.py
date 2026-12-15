"""Remote actors over the Agent2Agent (A2A) protocol.

A remote actor is just another Actor: the tree hands it a message and gets messages back,
while the work happens in a peer process, possibly built with another agent framework,
reached over A2A JSON-RPC `message/send`. The peer owns its tools; the actor never exposes
the local gateway to it, so a remote peer may only be declared with query capabilities and
every effect stays with local actors under the gateway's policy, approvals and Ledger.

The peer accounts for the tools it ran in a trace: an A2A data artifact named TRACE whose
`calls` list holds trace_entry records. This module owns that format for both sides. The
actor keeps only entries naming a capability it declares, at most MAX_REPORTED of them, and
reports them through its context, so they reach the Ledger as reported calls of this actor
and never as calls the gateway witnessed; the trace never reaches the reply or the facts.

Requests are signed before they leave, since a deployed peer sits behind an IAM-authenticated
Lambda Function URL: sigv4_signer signs them for AWS, unsigned leaves them as they are.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from hashlib import sha256
from json import dumps
from logging import getLogger
from typing import Any, Protocol

from a2a.types import DataPart as A2ADataPart
from a2a.types import (
    FilePart,
    FileWithUri,
    JSONRPCErrorResponse,
    MessageSendConfiguration,
    MessageSendParams,
    Part,
    Role,
    SendMessageRequest,
    SendMessageResponse,
    Task,
    TaskState,
)
from a2a.types import Message as A2AMessage
from a2a.types import TextPart as A2ATextPart
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from httpx import Client, Timeout
from primitives.actors import ActorContext, require_plain_name
from primitives.capabilities import CapabilityRegistry, Mode
from primitives.messages import Act, ArtifactRef, DataPart, Message, TextPart, new_message
from primitives.messages import Part as LocalPart
from pydantic import ValidationError

DEFAULT_TIMEOUT = 100.0
CONNECT_TIMEOUT = 5.0
MAX_REPLY_BYTES = 64 * 1024
MAX_REPORTED = 64
MAX_INPUT_CHARACTERS = 500
TRACE = "trace"
TRACE_KEY = "calls"
JSON = "application/json"

Signer = Callable[[str, str, Mapping[str, str], bytes], dict[str, str]]

_log = getLogger(__name__)


class HttpResponse(Protocol):
    """The parts of a streamed HTTP response a remote actor reads."""

    status_code: int

    def iter_bytes(self) -> Iterator[bytes]:
        """The body in chunks, read as they arrive."""
        ...


class HttpClient(Protocol):
    """A synchronous streaming HTTP client, such as httpx.Client or a Starlette TestClient."""

    def stream(
        self, method: str, url: str, *, content: bytes, headers: Mapping[str, str]
    ) -> AbstractContextManager[HttpResponse]:
        """Send a request and yield its response with the body still unread."""
        ...


def unsigned(method: str, url: str, headers: Mapping[str, str], body: bytes) -> dict[str, str]:
    """Signer for peers that need no request signature: the headers go out unchanged."""
    return dict(headers)


def sigv4_signer(credentials: Any, region: str, service: str = "lambda") -> Signer:
    """Signer adding AWS Signature Version 4 headers for service in region.

    credentials is a botocore credentials object; refreshable credentials, such as a Lambda
    role's, are read again on every request, so a long-lived signer never signs with expired
    keys. The signature covers the method, URL, headers and body, which therefore must be
    sent exactly as signed.
    """

    def sign(method: str, url: str, headers: Mapping[str, str], body: bytes) -> dict[str, str]:
        request = AWSRequest(method=method, url=url, data=body, headers=dict(headers))
        SigV4Auth(credentials, service, region).add_auth(request)
        return dict(request.headers.items())

    return sign


def trace_entry(capability: str, arguments: Any, status: str, result: Any) -> dict[str, str]:
    """The trace record of one tool run: what ran, on what, how it ended, and what it saw.

    arguments are kept, as `input`, in JSON cut to MAX_INPUT_CHARACTERS; result is kept only
    as the SHA-256 of its canonical JSON (sorted keys, no whitespace), enough to match it
    against a replay without shipping the data.
    """
    canonical = dumps(result, sort_keys=True, separators=(",", ":"), default=str)
    return {
        "capability": capability,
        "input": dumps(arguments, sort_keys=True, default=str)[:MAX_INPUT_CHARACTERS],
        "status": status,
        "result_sha256": sha256(canonical.encode()).hexdigest(),
    }


class RemoteActor:
    """Actor whose handling happens in an A2A peer at url.

    Each inbound message is sent as one blocking A2A `message/send`: its text and data parts
    become A2A parts, its id the A2A message id and JSON-RPC id, and its task, sender and act
    travel as metadata. No A2A context is reused, so every request starts a fresh
    conversation, as a local model-driven actor starts a fresh loop. The parts of the reply,
    the artifacts of a completed A2A task except the trace or the parts of a direct A2A
    message, come back as a result to the inbound sender. Anything else is answered with an
    error message whose data names the failure, and no exception escapes handle:
    remote-unreachable when the request could not be made, remote-status for a non-200
    status, remote-too-large for a body over MAX_REPLY_BYTES, remote-invalid-reply for a body
    that is not the A2A answer to this request, remote-error for a JSON-RPC error,
    remote-<state> for a task that did not complete, and remote-exception for anything else.
    A JSON-RPC success answering another request id is an invalid reply.
    A task's trace is reported whether it completed or not.

    Without a client, an httpx client is made that waits at most CONNECT_TIMEOUT to connect
    and at most timeout seconds for each read (and each write) of the exchange; timeout is a
    per-read bound, not a total deadline, so a peer that keeps trickling bytes could hold a
    request longer. A peer behind a buffered Function URL, like the deployed analyst, sends
    its whole answer at once after it finishes, so there the first read is the whole wait
    and the bound acts as a deadline; a streaming peer is additionally bounded by the
    watchdog. timeout must stay below the watchdog's, so a slow peer fails as this actor's
    error before the watchdog abandons the attempt. An injected client keeps its own
    timeouts.

    capabilities names the query capabilities the peer may use, so the tree's static checks
    see the same actor as the local twin and the trace is filtered to them; each must be a
    query of registry. An effect, or a declaration without a registry to check it against,
    raises ValueError, since an effect can only run under the local gateway. The actor never
    calls through its context, so nothing it declares is ever invoked on the peer's behalf.
    """

    def __init__(
        self,
        name: str,
        url: str,
        *,
        signer: Signer,
        capabilities: Sequence[str] = (),
        registry: CapabilityRegistry | None = None,
        client: HttpClient | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """Name the actor name, reaching the peer at url with requests signer signs."""
        require_plain_name(name)
        _require_queries(name, capabilities, registry)
        self.name = name
        self.capabilities = tuple(capabilities)
        self.timeout = timeout
        self._url = url
        self._signer = signer
        self._client: HttpClient = (
            client
            if client is not None
            else Client(timeout=Timeout(timeout, connect=CONNECT_TIMEOUT))
        )

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Ask the peer to handle message, report its trace and answer with what it replied."""
        try:
            act, parts, trace = self._exchange(message)
        except Exception:
            _log.exception("remote actor %s failed exchanging with %s", self.name, self._url)
            act, parts, trace = *_failure({"error": "remote-exception"}), []
        reported = self._reported(trace)
        if reported:
            context.report(reported)
        return [self._reply(message, act, parts)]

    def _exchange(self, message: Message) -> tuple[Act, list[LocalPart], list[Any]]:
        """Send message to the peer; the act and parts to answer with, and the peer's trace."""
        encoded = dumps(
            _request(message).model_dump(mode="json", by_alias=True, exclude_none=True)
        ).encode()
        headers = self._signer("POST", self._url, {"content-type": JSON}, encoded)
        received = self._receive(encoded, headers)
        if isinstance(received, dict):
            return *_failure(received), []
        try:
            reply = SendMessageResponse.model_validate_json(received).root
        except ValidationError:
            return *_failure({"error": "remote-invalid-reply"}), []
        if isinstance(reply, JSONRPCErrorResponse):
            return *_failure({"error": "remote-error", "detail": reply.error.message}), []
        if reply.id != message.id:
            return *_failure({"error": "remote-invalid-reply"}), []
        result = reply.result
        if isinstance(result, Task):
            return _task_outcome(result)
        return Act.RESULT, _local_parts(result.parts), []

    def _receive(self, encoded: bytes, headers: Mapping[str, str]) -> bytes | dict[str, Any]:
        """The body of the peer's 200 answer, or the error data saying why there is none."""
        body = bytearray()
        try:
            with self._client.stream("POST", self._url, content=encoded, headers=headers) as got:
                if got.status_code != 200:
                    return {"error": "remote-status", "status": got.status_code}
                for chunk in got.iter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_REPLY_BYTES:
                        return {"error": "remote-too-large", "limit": MAX_REPLY_BYTES}
        except Exception as error:
            return {"error": "remote-unreachable", "detail": type(error).__name__}
        return bytes(body)

    def _reported(self, trace: Sequence[Any]) -> list[dict[str, str]]:
        """The trace entries this actor vouches for: well-formed, declared, at most MAX_REPORTED."""
        kept: list[dict[str, str]] = []
        for entry in trace:
            if len(kept) >= MAX_REPORTED:
                break
            if not isinstance(entry, Mapping) or entry.get("capability") not in self.capabilities:
                continue
            fields = ("capability", "input", "status", "result_sha256")
            if not all(isinstance(entry.get(key), str) for key in fields):
                continue
            call = {key: entry[key] for key in fields}
            call["input"] = call["input"][:MAX_INPUT_CHARACTERS]
            kept.append(call)
        return kept

    def _reply(self, inbound: Message, act: Act, parts: Sequence[LocalPart]) -> Message:
        """Message from this actor answering inbound."""
        return new_message(
            task_id=inbound.task_id,
            sender=self.name,
            recipient=inbound.sender,
            act=act,
            parts=parts,
            in_reply_to=inbound.id,
            causal_parent=inbound.id,
        )


def _require_queries(
    name: str, capabilities: Sequence[str], registry: CapabilityRegistry | None
) -> None:
    """Refuse declared capabilities that are effects or cannot be checked against a registry."""
    if not capabilities:
        return
    if registry is None:
        raise ValueError(f"remote actor {name} declares capabilities without a registry")
    for capability_name in capabilities:
        declared = registry.get(capability_name)
        if declared is None:
            raise KeyError(f"remote actor {name} declares unknown capability {capability_name}")
        if declared.mode is not Mode.QUERY:
            raise ValueError(f"remote actor {name} cannot hold effect {capability_name}")


def _request(message: Message) -> SendMessageRequest:
    """The blocking A2A `message/send` request carrying message."""
    return SendMessageRequest(
        id=message.id,
        params=MessageSendParams(
            message=A2AMessage(
                role=Role.user,
                message_id=message.id,
                parts=[_a2a_part(part) for part in message.parts],
                metadata={
                    "task_id": message.task_id,
                    "sender": message.sender,
                    "act": message.act.value,
                },
            ),
            configuration=MessageSendConfiguration(blocking=True),
        ),
    )


def _a2a_part(part: LocalPart) -> Part:
    """The A2A part carrying one local message part."""
    if isinstance(part, TextPart):
        return Part(root=A2ATextPart(text=part.text))
    if isinstance(part, DataPart):
        return Part(root=A2ADataPart(data=part.data))
    return Part(root=FilePart(file=FileWithUri(uri=part.uri, mime_type=part.media_type)))


def _failure(data: dict[str, Any]) -> tuple[Act, list[LocalPart]]:
    """The error answer carrying data."""
    return Act.ERROR, [DataPart(data=data)]


def _task_outcome(task: Task) -> tuple[Act, list[LocalPart], list[Any]]:
    """The answer a task gives, and its trace, whatever its state.

    A completed task answers the parts of its artifacts other than the trace. Any other state
    is an error whose `remote` holds the merged data of the status message, where a peer
    explains why it failed.
    """
    answer: list[Part] = []
    trace: list[Any] = []
    for artifact in task.artifacts or []:
        if artifact.name != TRACE:
            answer.extend(artifact.parts)
            continue
        for part in artifact.parts:
            if isinstance(part.root, A2ADataPart):
                calls = part.root.data.get(TRACE_KEY)
                trace.extend(calls if isinstance(calls, list) else [])
    if task.status.state is TaskState.completed:
        return Act.RESULT, _local_parts(answer), trace
    status = task.status.message
    remote: dict[str, Any] = {}
    for part in _local_parts(status.parts) if status is not None else []:
        if isinstance(part, DataPart):
            remote.update(part.data)
    return *_failure({"error": f"remote-{task.status.state.value}", "remote": remote}), trace


def _local_parts(parts: Sequence[Part]) -> list[LocalPart]:
    """The local message parts of A2A parts; files carried inline have no local form."""
    found: list[LocalPart] = []
    for part in parts:
        root = part.root
        if isinstance(root, A2ATextPart):
            found.append(TextPart(text=root.text))
        elif isinstance(root, A2ADataPart):
            found.append(DataPart(data=root.data))
        elif isinstance(root.file, FileWithUri):
            found.append(ArtifactRef(uri=root.file.uri, media_type=root.file.mime_type or ""))
    return found
