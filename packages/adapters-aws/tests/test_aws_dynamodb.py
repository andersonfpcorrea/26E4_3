from types import SimpleNamespace
from typing import Any

import pytest
from boto3 import client
from botocore.exceptions import ClientError
from botocore.stub import ANY, Stubber
from langgraph.graph import END, START, StateGraph
from primitives.adapters.memory import HashingEmbedder
from primitives.knowledge import Document
from primitives.ledger import EntryKind
from primitives.messages import Act, DataPart, Message, TextPart, new_message
from primitives.state import Blackboard
from primitives.testing.contracts import KnowledgeContract, LeaseContract, LedgerContract
from primitives_aws.dynamodb import (
    DynamoKnowledge,
    DynamoLeases,
    DynamoLedger,
    LedgerWriteError,
    create_tables,
    dynamo_checkpointer,
)
from pydantic import BaseModel
from pytest import MonkeyPatch, fixture, raises


class TestDynamoLedger(LedgerContract):
    @fixture
    def store(self, dynamodb: Any, tables: dict[str, str]) -> DynamoLedger:
        return DynamoLedger(tables["ledger"], client=dynamodb)

    def test_payload_numbers_round_trip_exactly(self, store: DynamoLedger) -> None:
        payload = {"int": 3, "float": 1.0, "big": 2**60, "ratio": 0.1, "none": None}
        store.append("t1", EntryKind.MESSAGE, payload, dedupe_key="k")
        assert store.read("t1")[0].payload == payload
        assert isinstance(store.read("t1")[0].payload["float"], float)
        assert isinstance(store.find("t1", "k").payload["int"], int)

    def test_duplicate_does_not_advance_seq(self, store: DynamoLedger) -> None:
        store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k")
        assert store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k") is None
        assert store.append("t1", EntryKind.MESSAGE, {}).seq == 2

    def test_dedupe_marker_does_not_appear_in_history(self, store: DynamoLedger) -> None:
        store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k")
        assert [e.seq for e in store.read("t1", after_seq=0)] == [1]
        assert store.task_ids() == ["t1"]

    def test_default_client_comes_from_environment(
        self, dynamodb: Any, tables: dict[str, str]
    ) -> None:
        DynamoLedger(tables["ledger"]).append("t1", EntryKind.MESSAGE, {"a": 1})
        stored = DynamoLedger(tables["ledger"], client=dynamodb).read("t1")
        assert stored[0].payload == {"a": 1}

    def test_dedupe_keys_with_separators_stay_apart(self, store: DynamoLedger) -> None:
        first = store.append("a#b", EntryKind.MESSAGE, {"n": 1}, dedupe_key="c")
        second = store.append("a", EntryKind.MESSAGE, {"n": 2}, dedupe_key="b#c")
        assert first is not None and second is not None
        assert store.find("a#b", "c") == first
        assert store.find("a", "b#c") == second


def _stubbed_append(monkeypatch: MonkeyPatch, reasons: list[str], committed: bool) -> Any:
    monkeypatch.setattr("primitives_aws.dynamodb.uuid4", lambda: SimpleNamespace(hex="tok"))
    ddb = client("dynamodb", region_name="us-east-1")
    stub = Stubber(ddb)
    stub.add_response("get_item", {})
    stub.add_response("update_item", {"Attributes": {"value": {"N": "1"}}})
    stub.add_client_error(
        "transact_write_items",
        service_error_code="TransactionCanceledException",
        expected_params={"TransactItems": ANY, "ClientRequestToken": "tok"},
        modeled_fields={"CancellationReasons": [{"Code": code} for code in reasons]},
    )
    own = {"pk": {"S": "t1"}, "sk": {"N": "1"}, "token": {"S": "tok"}}
    stub.add_response("get_item", {"Item": own} if committed else {})
    return ddb, stub


def test_cancellation_after_own_commit_returns_the_entry(
    aws_env: None, monkeypatch: MonkeyPatch
) -> None:
    ddb, stub = _stubbed_append(
        monkeypatch, ["ConditionalCheckFailed", "ConditionalCheckFailed", "None"], True
    )
    with stub:
        entry = DynamoLedger("ledger", client=ddb).append(
            "t1", EntryKind.MESSAGE, {"a": 1}, dedupe_key="k"
        )
        stub.assert_no_pending_responses()
    assert entry is not None
    assert (entry.seq, entry.payload, entry.dedupe_key) == (1, {"a": 1}, "k")


def test_cancellation_by_another_writers_duplicate_returns_none(
    aws_env: None, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr("primitives_aws.dynamodb.uuid4", lambda: SimpleNamespace(hex="tok"))
    ddb = client("dynamodb", region_name="us-east-1")
    stub = Stubber(ddb)
    stub.add_response("get_item", {})
    stub.add_response("update_item", {"Attributes": {"value": {"N": "1"}}})
    stub.add_client_error(
        "transact_write_items",
        service_error_code="TransactionCanceledException",
        expected_params={"TransactItems": ANY, "ClientRequestToken": "tok"},
        modeled_fields={
            "CancellationReasons": [
                {"Code": "ConditionalCheckFailed"},
                {"Code": "ConditionalCheckFailed"},
                {"Code": "ConditionalCheckFailed"},
            ]
        },
    )
    theirs = {"pk": {"S": "t1"}, "sk": {"N": "1"}, "token": {"S": "other"}}
    stub.add_response(
        "get_item",
        {"Item": theirs},
        {
            "TableName": "ledger",
            "Key": {"pk": {"S": "t1"}, "sk": {"N": "1"}},
            "ConsistentRead": True,
        },
    )
    marker = {"pk": {"S": "dedupe#2:t1#k"}, "sk": {"N": "-1"}, "seq": {"N": "1"}}
    stub.add_response(
        "get_item",
        {"Item": marker},
        {
            "TableName": "ledger",
            "Key": {"pk": {"S": "dedupe#2:t1#k"}, "sk": {"N": "-1"}},
            "ConsistentRead": True,
        },
    )
    with stub:
        entry = DynamoLedger("ledger", client=ddb).append(
            "t1", EntryKind.MESSAGE, {"a": 1}, dedupe_key="k"
        )
        stub.assert_no_pending_responses()
    assert entry is None


@pytest.mark.parametrize(
    "code", ["ConditionalCheckFailedException", "TransactionConflictException"]
)
def test_a_close_that_loses_to_a_write_leaves_the_task_open(aws_env: None, code: str) -> None:
    ddb = client("dynamodb", region_name="us-east-1")
    stub = Stubber(ddb)
    stub.add_client_error("update_item", service_error_code=code)
    with stub:
        assert not DynamoLedger("ledger", client=ddb).close_task("t1", 3)


def test_a_close_failing_otherwise_raises(aws_env: None) -> None:
    ddb = client("dynamodb", region_name="us-east-1")
    stub = Stubber(ddb)
    stub.add_client_error("update_item", service_error_code="InternalServerError")
    with stub, raises(ClientError):
        DynamoLedger("ledger", client=ddb).close_task("t1", 3)


def test_non_retryable_cancellation_raises(aws_env: None, monkeypatch: MonkeyPatch) -> None:
    ddb, stub = _stubbed_append(monkeypatch, ["ValidationError", "None"], False)
    with stub, raises(LedgerWriteError, match="ValidationError"):
        DynamoLedger("ledger", client=ddb).append("t1", EntryKind.MESSAGE, {})


class TestDynamoLeases(LeaseContract):
    @fixture
    def store(self, dynamodb: Any, tables: dict[str, str]) -> DynamoLeases:
        return DynamoLeases(tables["leases"], client=dynamodb)

    def test_fractional_clock_values(self, store: DynamoLeases) -> None:
        assert store.acquire("t1", "a", ttl_seconds=0.5, now=100.25)
        assert not store.acquire("t1", "b", ttl_seconds=1, now=100.5)
        assert store.acquire("t1", "b", ttl_seconds=1, now=100.75)


class TestDynamoKnowledge(KnowledgeContract):
    @fixture
    def store(self, dynamodb: Any, tables: dict[str, str]) -> DynamoKnowledge:
        return DynamoKnowledge(tables["knowledge"], HashingEmbedder(), client=dynamodb)

    def test_identical_text_scores_one(self, store: DynamoKnowledge) -> None:
        store.ingest(Document(id="a", text="lambda alias rollback"))
        assert abs(store.search("lambda alias rollback", k=1)[0].score - 1.0) < 1e-9

    def test_search_spans_many_documents(self, store: DynamoKnowledge) -> None:
        for i in range(40):
            store.ingest(Document(id=f"d{i}", text=f"runbook {i} " + "padding " * 150))
        store.ingest(Document(id="target", text="zebracrossing"))
        assert store.search("zebracrossing", k=1)[0].document_id == "target"

    def test_non_positive_k_returns_nothing(self, store: DynamoKnowledge) -> None:
        store.ingest(Document(id="a", text="one"))
        assert store.search("one", k=0) == []


def test_create_tables_is_idempotent(dynamodb: Any, tables: dict[str, str]) -> None:
    create_tables(dynamodb, **tables)
    assert set(dynamodb.list_tables()["TableNames"]) == set(tables.values())


def _echo_graph(checkpointer: Any) -> Any:
    def reply(state: Blackboard) -> dict[str, Any]:
        inbound = state["inbox"][-1]
        answer = new_message(
            task_id=state["task_id"],
            sender="echo",
            recipient=inbound.sender,
            act=Act.RESULT,
            parts=[DataPart(data={"seen": inbound.id})],
            in_reply_to=inbound.id,
        )
        return {"inbox": [answer], "facts": {"replied": True}}

    builder = StateGraph(Blackboard)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile(checkpointer=checkpointer)


def _round_trip(checkpointer: Any) -> None:
    inbound = new_message(
        task_id="t1",
        sender="human",
        recipient="echo",
        act=Act.REQUEST,
        parts=[TextPart(text="hello")],
        id="m1",
    )
    config = {"configurable": {"thread_id": "t1"}}
    _echo_graph(checkpointer).invoke({"task_id": "t1", "inbox": [inbound], "facts": {}}, config)
    restored = _echo_graph(checkpointer).get_state(config).values
    assert restored["inbox"][0] == inbound
    assert isinstance(restored["inbox"][1], Message)
    assert restored["inbox"][1].parts == (DataPart(data={"seen": "m1"}),)
    assert restored["facts"] == {"replied": True}


class _Foreign(BaseModel):
    value: int


def test_checkpointer_serde_revives_only_allowlisted_types(
    dynamodb: Any, tables: dict[str, str]
) -> None:
    serde = dynamo_checkpointer(tables["checkpoints"], None).serde
    message = new_message(task_id="t", sender="a", recipient="b", act=Act.INFORM)
    assert serde.loads_typed(serde.dumps_typed(message)) == message
    assert not isinstance(serde.loads_typed(serde.dumps_typed(_Foreign(value=1))), _Foreign)


def test_checkpointer_round_trips_messages(dynamodb: Any, tables: dict[str, str]) -> None:
    _round_trip(dynamo_checkpointer(tables["checkpoints"], None))


def test_checkpointer_with_offload_bucket_round_trips_messages(
    dynamodb: Any, tables: dict[str, str]
) -> None:
    client("s3", region_name="us-east-1").create_bucket(Bucket="checkpoint-offload")
    _round_trip(dynamo_checkpointer(tables["checkpoints"], "checkpoint-offload"))
