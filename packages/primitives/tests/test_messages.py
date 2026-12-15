from primitives.messages import (
    Act,
    DataPart,
    Message,
    TextPart,
    data_of,
    message_id,
    new_message,
)


def test_message_id_is_stable():
    assert message_id("telegram", "123") == message_id("telegram", "123") == "telegram:123"


def test_new_message_fills_id_and_roundtrips_json():
    m = new_message(
        task_id="t1",
        sender="a",
        recipient="b",
        act=Act.INFORM,
        parts=[TextPart(text="hi"), DataPart(data={"x": 1})],
    )
    assert len(m.id) == 32
    assert Message.model_validate_json(m.model_dump_json()) == m


def test_data_of_merges_parts_later_wins():
    m = new_message(
        task_id="t",
        sender="a",
        recipient="b",
        act=Act.RESULT,
        parts=[DataPart(data={"a": 1, "b": 1}), DataPart(data={"b": 2})],
    )
    assert data_of(m) == {"a": 1, "b": 2}


def test_acts_are_exactly_nine():
    assert {a.value for a in Act} == {
        "inform",
        "request",
        "propose",
        "approve",
        "reject",
        "delegate",
        "result",
        "error",
        "cancel",
    }
