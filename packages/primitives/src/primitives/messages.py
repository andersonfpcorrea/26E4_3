from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class Act(StrEnum):
    """Communicative intent of a message, the closed vocabulary agents use to interact."""

    INFORM = "inform"
    REQUEST = "request"
    PROPOSE = "propose"
    APPROVE = "approve"
    REJECT = "reject"
    DELEGATE = "delegate"
    RESULT = "result"
    ERROR = "error"
    CANCEL = "cancel"


class TextPart(BaseModel):
    """Plain text content of a message."""

    kind: Literal["text"] = "text"
    text: str


class DataPart(BaseModel):
    """Structured JSON-compatible content of a message."""

    kind: Literal["data"] = "data"
    data: dict[str, Any]


class ArtifactRef(BaseModel):
    """Reference to an externally stored artifact, addressed by URI and media type."""

    kind: Literal["artifact"] = "artifact"
    uri: str
    media_type: str


Part = Annotated[TextPart | DataPart | ArtifactRef, Field(discriminator="kind")]


class Message(BaseModel, frozen=True):
    """Immutable envelope exchanged between agents within a task."""

    id: str
    task_id: str
    sender: str
    recipient: str
    act: Act
    parts: tuple[Part, ...] = ()
    in_reply_to: str | None = None
    causal_parent: str | None = None
    trace_id: str | None = None


APPROVAL_PREFIX = "approval:"

NOTIFY_PREFIX = "notify:"

NO_OUTPUT_PREFIX = "no-output:"

RESERVED_ID_PREFIXES = (APPROVAL_PREFIX, NOTIFY_PREFIX, NO_OUTPUT_PREFIX)


def reserved_id(message_id: str) -> bool:
    """Whether a message id lies in the namespace the core mints its own message ids in.

    Approval requests, notifications and silent-run replies carry ids under these prefixes;
    neither an outside sender nor an actor may claim one.
    """
    return message_id.startswith(RESERVED_ID_PREFIXES)


def message_id(source: str, source_id: str) -> str:
    """Build a stable message id from a source system and its native id."""
    return f"{source}:{source_id}"


def new_message(
    *,
    task_id: str,
    sender: str,
    recipient: str,
    act: Act,
    parts: Sequence[Part] = (),
    in_reply_to: str | None = None,
    causal_parent: str | None = None,
    id: str | None = None,
) -> Message:
    """Create a message, generating a unique id when none is supplied."""
    return Message(
        id=id if id is not None else uuid4().hex,
        task_id=task_id,
        sender=sender,
        recipient=recipient,
        act=act,
        parts=tuple(parts),
        in_reply_to=in_reply_to,
        causal_parent=causal_parent,
    )


def data_of(message: Message) -> dict[str, Any]:
    """Merge the data of all structured parts of a message, later parts winning."""
    merged: dict[str, Any] = {}
    for part in message.parts:
        if isinstance(part, DataPart):
            merged.update(part.data)
    return merged
