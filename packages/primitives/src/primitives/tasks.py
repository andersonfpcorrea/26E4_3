from enum import StrEnum


class TaskState(StrEnum):
    """Lifecycle phase of a task, from acceptance through work to a final outcome."""

    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    REJECTED = "rejected"


TERMINAL: frozenset[TaskState] = frozenset(
    {
        TaskState.COMPLETED,
        TaskState.FAILED,
        TaskState.CANCELED,
        TaskState.REJECTED,
    }
)

_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.SUBMITTED: frozenset({TaskState.WORKING, TaskState.REJECTED, TaskState.CANCELED}),
    TaskState.WORKING: frozenset(
        {
            TaskState.INPUT_REQUIRED,
            TaskState.COMPLETED,
            TaskState.FAILED,
            TaskState.CANCELED,
        }
    ),
    TaskState.INPUT_REQUIRED: frozenset({TaskState.WORKING, TaskState.CANCELED, TaskState.FAILED}),
}


def can_transition(current: TaskState, target: TaskState) -> bool:
    """Report whether a task may move from one lifecycle state to another.

    Staying in the same state is always permitted so that repeated writes are idempotent,
    and terminal states have no outgoing edges.
    """
    if current == target:
        return True
    return target in _TRANSITIONS.get(current, frozenset())
