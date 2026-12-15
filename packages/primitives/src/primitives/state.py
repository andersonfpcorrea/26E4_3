from collections.abc import Iterable
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from primitives.gateway import ApprovalRequest
from primitives.messages import Act, ArtifactRef, DataPart, Message, TextPart


def merge_facts(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Shallow-merge two fact maps, with keys from the later map winning."""
    return {**a, **b}


class Blackboard(TypedDict):
    """Shared graph state of a task: the ordered message log and the accumulated facts."""

    task_id: str
    inbox: Annotated[list[Message], add]
    facts: Annotated[dict[str, Any], merge_facts]


def latest_for(state: Blackboard, recipient: str) -> Message | None:
    """Return the most recent message addressed to the recipient, or None when there is none."""
    for message in reversed(state["inbox"]):
        if message.recipient == recipient:
            return message
    return None


def checkpoint_serde(extra: Iterable[type] = ()) -> JsonPlusSerializer:
    """Build a checkpoint serializer that restores the primitives' Blackboard types.

    Pass it as the checkpointer's serde so messages and pending approval requests are revived
    from an explicit allowlist instead of LangGraph's permissive fallback; extra types extend
    the allowlist for application values kept in facts.
    """
    return JsonPlusSerializer(
        allowed_msgpack_modules=[
            Message,
            Act,
            TextPart,
            DataPart,
            ArtifactRef,
            ApprovalRequest,
            *extra,
        ]
    )
