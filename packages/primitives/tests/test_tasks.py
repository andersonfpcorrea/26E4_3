import pytest
from primitives.tasks import TaskState, can_transition


@pytest.mark.parametrize(
    "a,b",
    [
        ("submitted", "working"),
        ("working", "input-required"),
        ("input-required", "working"),
        ("working", "completed"),
        ("working", "working"),
    ],
)
def test_allowed(a, b):
    assert can_transition(TaskState(a), TaskState(b))


@pytest.mark.parametrize(
    "a,b",
    [
        ("completed", "working"),
        ("submitted", "completed"),
        ("canceled", "input-required"),
    ],
)
def test_refused(a, b):
    assert not can_transition(TaskState(a), TaskState(b))
