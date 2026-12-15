from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from json import dumps, loads
from math import sqrt
from random import uniform
from time import sleep
from typing import Any
from uuid import uuid4

from boto3 import client as create_client
from botocore.exceptions import ClientError
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph_checkpoint_aws import DynamoDBSaver
from primitives.knowledge import Document, Embedder, Passage, chunk
from primitives.ledger import EntryKind, LedgerEntry
from primitives.state import checkpoint_serde

_HEAD_SK = 0
_DEDUPE_SK = -1
_COUNTER_SK = -2
_RECENCY_COUNTER_PK = "recency#counter"
_RECENCY_INDEX = "recency"
_RECENCY_PARTITION = "task"
_OPEN_INDEX = "open"
_CLOSE_LOST = frozenset({"ConditionalCheckFailedException", "TransactionConflictException"})
_MAX_ATTEMPTS = 64
_DOCUMENT_SK = "document"
_CHUNK_PREFIX = "chunk#"
_RETRYABLE_CANCELLATIONS = frozenset(
    {"ConditionalCheckFailed", "TransactionConflict", "ThrottlingError"}
)


class LedgerContentionError(RuntimeError):
    """Raised when an append keeps losing the race for a task's next seq."""


class LedgerWriteError(RuntimeError):
    """Raised when DynamoDB rejects an append for a reason retrying cannot fix."""


class DynamoLedger:
    """LedgerStore, OpenTaskIndex and BackwardReader on one DynamoDB table.

    Seqs are gap-free per task and dedupe is atomic.

    Table schema (see create_tables): partition key `pk` (S), sort key `sk` (N), on demand.

    - Entry: `pk=task_id`, `sk=seq` (>= 1) with `kind`, `payload` (the JSON text of the
      payload, so numbers round-trip exactly and stored history cannot alias caller data),
      `recorded_at` (ISO 8601, informational), the writing attempt's `token` and optional
      `dedupe_key`, `trace_id`.
    - Task head: `pk=task_id`, `sk=0` with `last_seq`, `recency` (N), `recency_pk` and, while
      the task is open, `open_pk`.
    - Dedupe marker: `pk=dedupe#{len(task_id)}:{task_id}#{key}`, `sk=-1` with the `seq` it
      was recorded at; the length prefix keeps task ids and keys containing `#` apart.
    - Recency counter: `pk=recency#counter`, `sk=-2` with a monotonically increasing `value`.
    - GSI `recency`: partition `recency_pk` (S, always "task"), sort `recency` (N), keys only;
      sparse, so it holds only task heads and lists task ids most recently written first.
      Index reads are eventually consistent, so a just-written task may list a moment late.
    - GSI `open`: partition `open_pk` (S, always "task"), sort `recency` (N), keys only; sparse
      over the heads that carry `open_pk`, so it lists open tasks most recently written first.
      Every append sets `open_pk` in its transaction; close_task removes it with an update
      conditioned on `last_seq` still being the seq the caller saw, so a racing write wins.

    Append is optimistic concurrency over the task head. It reads `last_seq` (strongly
    consistent), takes a fresh recency number from the counter, then commits one
    TransactWriteItems that (a) moves the head from the expected `last_seq` to `last_seq + 1`,
    (b) puts the entry at that seq if absent, and (c) puts the dedupe marker if absent. All
    three commit or none do, so a duplicate never consumes a seq and two writers never share
    one. Each attempt carries a fresh ClientRequestToken, also stored on the entry, so
    botocore's retries of that attempt are idempotent and a cancellation reported after our
    own commit is recognised by reading the token back and returns the entry. Otherwise, when
    the marker exists the append was a duplicate and returns None; when every cancellation
    reason is a lost condition, a conflict or throttling, another writer moved the head and the
    append retries with jittered backoff; any other reason raises LedgerWriteError. Recency
    numbers come from an atomic counter rather than a clock, and each committed head takes
    one drawn after the previous commit, so per-task recency only grows.
    """

    def __init__(self, table_name: str, client: Any = None) -> None:
        self._table = table_name
        self._client = client if client is not None else create_client("dynamodb")

    def append(
        self,
        task_id: str,
        kind: EntryKind,
        payload: dict[str, Any],
        *,
        dedupe_key: str | None = None,
        trace_id: str | None = None,
    ) -> LedgerEntry | None:
        """Record an entry with the next gap-free seq, or return None on a duplicate key."""
        body = dumps(payload)
        for attempt in range(_MAX_ATTEMPTS):
            expected = self._last_seq(task_id)
            entry = LedgerEntry(
                task_id=task_id,
                seq=expected + 1,
                kind=kind,
                payload=loads(body),
                dedupe_key=dedupe_key,
                trace_id=trace_id,
                recorded_at=datetime.now(UTC),
            )
            token = uuid4().hex
            try:
                self._client.transact_write_items(
                    TransactItems=self._append_items(
                        entry, body, expected, self._next_recency(), token
                    ),
                    ClientRequestToken=token,
                )
                return entry
            except ClientError as error:
                if error.response["Error"]["Code"] != "TransactionCanceledException":
                    raise
                reasons = {
                    reason.get("Code", "None")
                    for reason in error.response.get("CancellationReasons", [])
                } - {"None"}
            if self._written_by(task_id, entry.seq, token):
                return entry
            if dedupe_key is not None and self._marker_seq(task_id, dedupe_key) is not None:
                return None
            if not reasons or not reasons <= _RETRYABLE_CANCELLATIONS:
                raise LedgerWriteError(
                    f"append to task {task_id!r} was cancelled for {sorted(reasons) or 'no reason'}"
                )
            sleep(uniform(0, min(0.05, 0.001 * 2**attempt)))
        raise LedgerContentionError(
            f"append to task {task_id!r} lost the seq race {_MAX_ATTEMPTS} times"
        )

    def read(self, task_id: str, after_seq: int = 0) -> list[LedgerEntry]:
        """Return the task's entries with seq greater than after_seq, in seq order."""
        items = _query(
            self._client,
            TableName=self._table,
            KeyConditionExpression="pk = :pk AND sk > :after",
            ExpressionAttributeValues={
                ":pk": {"S": task_id},
                ":after": {"N": str(max(after_seq, _HEAD_SK))},
            },
            ConsistentRead=True,
        )
        return [_entry(item) for item in items]

    def read_back(
        self, task_id: str, before_seq: int | None = None, limit: int = 100
    ) -> list[LedgerEntry]:
        """Return up to limit of the task's entries with seq below before_seq, newest first.

        One strongly consistent query read backwards, so only the entries returned are read.
        """
        if limit <= 0 or (before_seq is not None and before_seq <= 1):
            return []
        values: dict[str, Any] = {":pk": {"S": task_id}, ":head": {"N": str(_HEAD_SK)}}
        condition = "pk = :pk AND sk > :head"
        if before_seq is not None:
            condition = "pk = :pk AND sk BETWEEN :first AND :last"
            values = {
                ":pk": {"S": task_id},
                ":first": {"N": "1"},
                ":last": {"N": str(before_seq - 1)},
            }
        response = self._client.query(
            TableName=self._table,
            KeyConditionExpression=condition,
            ExpressionAttributeValues=values,
            ScanIndexForward=False,
            Limit=limit,
            ConsistentRead=True,
        )
        return [_entry(item) for item in response.get("Items", [])]

    def find(self, task_id: str, dedupe_key: str) -> LedgerEntry | None:
        """Return the task's entry recorded under dedupe_key, or None."""
        seq = self._marker_seq(task_id, dedupe_key)
        if seq is None:
            return None
        item = self._get(task_id, seq)
        return _entry(item) if item is not None else None

    def task_ids(self, limit: int = 100) -> list[str]:
        """Return up to limit task ids, the most recently written first."""
        if limit <= 0:
            return []
        response = self._client.query(
            TableName=self._table,
            IndexName=_RECENCY_INDEX,
            KeyConditionExpression="recency_pk = :partition",
            ExpressionAttributeValues={":partition": {"S": _RECENCY_PARTITION}},
            ScanIndexForward=False,
            Limit=limit,
        )
        return [item["pk"]["S"] for item in response.get("Items", [])]

    def open_task_ids(self, limit: int = 100) -> list[str]:
        """Return up to limit tasks written since they were last closed, most recent first."""
        if limit <= 0:
            return []
        response = self._client.query(
            TableName=self._table,
            IndexName=_OPEN_INDEX,
            KeyConditionExpression="open_pk = :partition",
            ExpressionAttributeValues={":partition": {"S": _RECENCY_PARTITION}},
            ScanIndexForward=False,
            Limit=limit,
        )
        return [item["pk"]["S"] for item in response.get("Items", [])]

    def close_task(self, task_id: str, seq: int) -> bool:
        """Close the task unless an entry was written after seq; False when it was.

        A close that collides with an append in flight (TransactionConflict) also returns
        False, leaving the task open for the next reader.
        """
        try:
            self._client.update_item(
                TableName=self._table,
                Key=_ledger_key(task_id, _HEAD_SK),
                UpdateExpression="REMOVE open_pk",
                ConditionExpression="last_seq = :seq",
                ExpressionAttributeValues={":seq": {"N": str(seq)}},
            )
        except ClientError as error:
            if error.response["Error"]["Code"] in _CLOSE_LOST:
                return False
            raise
        return True

    def _append_items(
        self, entry: LedgerEntry, body: str, expected: int, recency: int, token: str
    ) -> list[dict[str, Any]]:
        head_condition = "attribute_not_exists(pk)" if expected == 0 else "last_seq = :expected"
        head_values: dict[str, Any] = {
            ":next": {"N": str(entry.seq)},
            ":recency": {"N": str(recency)},
            ":partition": {"S": _RECENCY_PARTITION},
        }
        if expected != 0:
            head_values[":expected"] = {"N": str(expected)}
        record: dict[str, Any] = {
            "pk": {"S": entry.task_id},
            "sk": {"N": str(entry.seq)},
            "kind": {"S": entry.kind.value},
            "payload": {"S": body},
            "recorded_at": {"S": entry.recorded_at.isoformat()},
            "token": {"S": token},
        }
        if entry.dedupe_key is not None:
            record["dedupe_key"] = {"S": entry.dedupe_key}
        if entry.trace_id is not None:
            record["trace_id"] = {"S": entry.trace_id}
        items: list[dict[str, Any]] = [
            {
                "Update": {
                    "TableName": self._table,
                    "Key": _ledger_key(entry.task_id, _HEAD_SK),
                    "UpdateExpression": (
                        "SET last_seq = :next, recency = :recency, recency_pk = :partition, "
                        "open_pk = :partition"
                    ),
                    "ConditionExpression": head_condition,
                    "ExpressionAttributeValues": head_values,
                }
            },
            {
                "Put": {
                    "TableName": self._table,
                    "Item": record,
                    "ConditionExpression": "attribute_not_exists(pk)",
                }
            },
        ]
        if entry.dedupe_key is not None:
            items.append(
                {
                    "Put": {
                        "TableName": self._table,
                        "Item": {
                            **_ledger_key(_marker_pk(entry.task_id, entry.dedupe_key), _DEDUPE_SK),
                            "seq": {"N": str(entry.seq)},
                        },
                        "ConditionExpression": "attribute_not_exists(pk)",
                    }
                }
            )
        return items

    def _last_seq(self, task_id: str) -> int:
        item = self._get(task_id, _HEAD_SK)
        return int(item["last_seq"]["N"]) if item is not None else 0

    def _written_by(self, task_id: str, seq: int, token: str) -> bool:
        item = self._get(task_id, seq)
        return item is not None and item.get("token", {}).get("S") == token

    def _marker_seq(self, task_id: str, dedupe_key: str) -> int | None:
        item = self._get(_marker_pk(task_id, dedupe_key), _DEDUPE_SK)
        return int(item["seq"]["N"]) if item is not None else None

    def _next_recency(self) -> int:
        response = self._client.update_item(
            TableName=self._table,
            Key=_ledger_key(_RECENCY_COUNTER_PK, _COUNTER_SK),
            UpdateExpression="ADD #value :one",
            ExpressionAttributeNames={"#value": "value"},
            ExpressionAttributeValues={":one": {"N": "1"}},
            ReturnValues="UPDATED_NEW",
        )
        return int(response["Attributes"]["value"]["N"])

    def _get(self, pk: str, sk: int) -> dict[str, Any] | None:
        response = self._client.get_item(
            TableName=self._table, Key=_ledger_key(pk, sk), ConsistentRead=True
        )
        return response.get("Item")


class DynamoLeases:
    """LeaseStore on a DynamoDB table, one item per task, claimed by conditional writes.

    Table schema (see create_tables): partition key `pk` (S) holding the task id, on demand;
    each item carries `holder` (S) and `expires_at` (N, on the caller-supplied clock).
    Acquire is a single conditional PutItem that succeeds only when the item is absent, the
    holder already owns it, or it expired; release is a DeleteItem conditioned on the holder,
    so an expired holder can never drop a lease that has since moved to someone else.
    """

    def __init__(self, table_name: str, client: Any = None) -> None:
        self._table = table_name
        self._client = client if client is not None else create_client("dynamodb")

    def acquire(self, task_id: str, holder: str, ttl_seconds: float, now: float) -> bool:
        """Claim the task when unclaimed, expired, or already held by holder."""
        try:
            self._client.put_item(
                TableName=self._table,
                Item={
                    "pk": {"S": task_id},
                    "holder": {"S": holder},
                    "expires_at": {"N": _number(now + ttl_seconds)},
                },
                ConditionExpression=(
                    "attribute_not_exists(pk) OR holder = :holder OR expires_at <= :now"
                ),
                ExpressionAttributeValues={
                    ":holder": {"S": holder},
                    ":now": {"N": _number(now)},
                },
            )
        except ClientError as error:
            if error.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return False
            raise
        return True

    def release(self, task_id: str, holder: str) -> None:
        """Drop the lease when holder owns it; otherwise do nothing."""
        try:
            self._client.delete_item(
                TableName=self._table,
                Key={"pk": {"S": task_id}},
                ConditionExpression="holder = :holder",
                ExpressionAttributeValues={":holder": {"S": holder}},
            )
        except ClientError as error:
            if error.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise


class DynamoKnowledge:
    """KnowledgeStore on a DynamoDB table, ranking chunks by brute-force cosine similarity.

    Table schema (see create_tables): partition key `pk` (S) holding the document id, sort
    key `sk` (S), on demand.

    - Document head: `sk=document` with `version` (S) and `metadata` (M of S).
    - Chunk: `sk=chunk#n` with `version`, `text` and `embedding` (L of N, stored as Decimal).

    Ingest writes the new chunks tagged with a fresh version, then points the head at that
    version, then deletes chunks beyond the new count; search scans the table and keeps only
    chunks whose version matches their head, so stale chunks never surface (while a re-ingest
    is in flight the document may briefly return fewer chunks, never mixed ones). The corpus is
    small, so search embeds the query with the injected Embedder and ranks every candidate in
    process; a native vector index can replace the scan behind the same contract.
    """

    def __init__(self, table_name: str, embedder: Embedder, client: Any = None) -> None:
        self._table = table_name
        self._embedder = embedder
        self._client = client if client is not None else create_client("dynamodb")

    def ingest(self, document: Document) -> int:
        """Chunk and embed the document, replacing any earlier version; return the chunk count.

        Ingests of different documents may run concurrently, but ingests of the same document
        id must not: both rewrite the same chunk items and the last head written wins.
        """
        texts = chunk(document.text)
        vectors = self._embedder.embed(texts)
        version = uuid4().hex
        self._batch_write(
            {
                "PutRequest": {
                    "Item": {
                        "pk": {"S": document.id},
                        "sk": {"S": f"{_CHUNK_PREFIX}{index}"},
                        "version": {"S": version},
                        "text": {"S": text},
                        "embedding": {"L": [{"N": _number(v)} for v in vector]},
                    }
                }
            }
            for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        )
        self._client.put_item(
            TableName=self._table,
            Item={
                "pk": {"S": document.id},
                "sk": {"S": _DOCUMENT_SK},
                "version": {"S": version},
                "metadata": {"M": {k: {"S": v} for k, v in document.metadata.items()}},
            },
        )
        stale = _query(
            self._client,
            TableName=self._table,
            KeyConditionExpression="pk = :pk AND begins_with(sk, :prefix)",
            FilterExpression="version <> :version",
            ProjectionExpression="pk, sk",
            ExpressionAttributeValues={
                ":pk": {"S": document.id},
                ":prefix": {"S": _CHUNK_PREFIX},
                ":version": {"S": version},
            },
            ConsistentRead=True,
        )
        self._batch_write({"DeleteRequest": {"Key": key}} for key in stale)
        return len(texts)

    def search(
        self, query: str, k: int = 5, filters: Mapping[str, str] | None = None
    ) -> list[Passage]:
        """Return the top k chunks by cosine similarity among documents matching all filters."""
        if k <= 0:
            return []
        heads: dict[str, tuple[str, dict[str, str]]] = {}
        chunks: list[tuple[str, str, str, list[float]]] = []
        for item in _scan(self._client, TableName=self._table, ConsistentRead=True):
            document_id = item["pk"]["S"]
            if item["sk"]["S"] == _DOCUMENT_SK:
                metadata = {key: value["S"] for key, value in item["metadata"]["M"].items()}
                heads[document_id] = (item["version"]["S"], metadata)
            else:
                chunks.append(
                    (
                        document_id,
                        item["version"]["S"],
                        item["text"]["S"],
                        [float(v["N"]) for v in item["embedding"]["L"]],
                    )
                )
        wanted = filters or {}
        query_vector = self._embedder.embed([query])[0]
        passages = [
            Passage(
                document_id=document_id,
                text=text,
                score=_cosine(query_vector, vector),
                metadata=heads[document_id][1],
            )
            for document_id, version, text, vector in chunks
            if document_id in heads
            and heads[document_id][0] == version
            and all(heads[document_id][1].get(key) == value for key, value in wanted.items())
        ]
        passages.sort(key=lambda passage: passage.score, reverse=True)
        return passages[:k]

    def _batch_write(self, requests: Iterable[dict[str, Any]]) -> None:
        pending = list(requests)
        while pending:
            batch, pending = pending[:25], pending[25:]
            unprocessed: dict[str, Any] = {self._table: batch}
            for attempt in range(_MAX_ATTEMPTS):
                response = self._client.batch_write_item(RequestItems=unprocessed)
                unprocessed = response.get("UnprocessedItems") or {}
                if not unprocessed:
                    break
                sleep(uniform(0, min(1.0, 0.01 * 2**attempt)))
            else:
                raise RuntimeError(f"batch write to {self._table!r} left items unprocessed")


class _PrimitivesDynamoDBSaver(DynamoDBSaver):
    """DynamoDBSaver whose serializer is fixed before the saver wires its storage."""

    def __init__(self, *, serde: SerializerProtocol, **kwargs: Any) -> None:
        """Fix serde as the serializer, then wire the saver's storage from kwargs."""
        self.serde = serde
        super().__init__(**kwargs)


def dynamo_checkpointer(
    table_name: str, bucket: str | None, *, extra: Iterable[type] = ()
) -> BaseCheckpointSaver:
    """Build a LangGraph checkpointer persisting task graphs to DynamoDB.

    Wraps langgraph_checkpoint_aws.DynamoDBSaver with the primitives' checkpoint_serde, so
    Blackboard messages and approval requests revive from the allowlist (extra extends it).
    Reads are strongly consistent, so a worker resuming a thread sees the checkpoint another
    worker just wrote; when bucket is given, checkpoints too large for an item go to S3. The
    region and credentials come from the environment. The table needs string keys `PK`/`SK`
    (see create_tables).
    """
    return _PrimitivesDynamoDBSaver(
        serde=checkpoint_serde(extra),
        table_name=table_name,
        s3_offload_config={"bucket_name": bucket} if bucket is not None else None,
        consistent_read=True,
    )


def create_tables(
    client: Any, *, ledger: str, leases: str, knowledge: str, checkpoints: str
) -> None:
    """Create the four agent tables, on demand, skipping any that already exist.

    The definitions match the CDK agent stack: ledger (`pk` S, `sk` N, keys-only GSIs
    `recency` on `recency_pk` S / `recency` N and `open` on `open_pk` S / `recency` N),
    leases (`pk` S), knowledge (`pk` S, `sk` S) and checkpoints (`PK` S, `SK` S, the layout
    DynamoDBSaver expects). Used by tests under moto and by local tooling; deployed tables
    come from the stack.
    """
    existing = set(_table_names(client))
    definitions = {
        ledger: {
            "AttributeDefinitions": [
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "N"},
                {"AttributeName": "recency_pk", "AttributeType": "S"},
                {"AttributeName": "recency", "AttributeType": "N"},
                {"AttributeName": "open_pk", "AttributeType": "S"},
            ],
            "KeySchema": [
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            "GlobalSecondaryIndexes": [
                {
                    "IndexName": _RECENCY_INDEX,
                    "KeySchema": [
                        {"AttributeName": "recency_pk", "KeyType": "HASH"},
                        {"AttributeName": "recency", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "KEYS_ONLY"},
                },
                {
                    "IndexName": _OPEN_INDEX,
                    "KeySchema": [
                        {"AttributeName": "open_pk", "KeyType": "HASH"},
                        {"AttributeName": "recency", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "KEYS_ONLY"},
                },
            ],
        },
        leases: {
            "AttributeDefinitions": [{"AttributeName": "pk", "AttributeType": "S"}],
            "KeySchema": [{"AttributeName": "pk", "KeyType": "HASH"}],
        },
        knowledge: {
            "AttributeDefinitions": [
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "S"},
            ],
            "KeySchema": [
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
        },
        checkpoints: {
            "AttributeDefinitions": [
                {"AttributeName": "PK", "AttributeType": "S"},
                {"AttributeName": "SK", "AttributeType": "S"},
            ],
            "KeySchema": [
                {"AttributeName": "PK", "KeyType": "HASH"},
                {"AttributeName": "SK", "KeyType": "RANGE"},
            ],
        },
    }
    for name, definition in definitions.items():
        if name not in existing:
            client.create_table(TableName=name, BillingMode="PAY_PER_REQUEST", **definition)
    for name in definitions:
        client.get_waiter("table_exists").wait(
            TableName=name, WaiterConfig={"Delay": 1, "MaxAttempts": 30}
        )


def _table_names(client: Any) -> Iterator[str]:
    for page in client.get_paginator("list_tables").paginate():
        yield from page.get("TableNames", [])


def _query(client: Any, **request: Any) -> list[dict[str, Any]]:
    return [
        item for page in client.get_paginator("query").paginate(**request) for item in page["Items"]
    ]


def _scan(client: Any, **request: Any) -> Iterator[dict[str, Any]]:
    for page in client.get_paginator("scan").paginate(**request):
        yield from page["Items"]


def _ledger_key(pk: str, sk: int) -> dict[str, Any]:
    return {"pk": {"S": pk}, "sk": {"N": str(sk)}}


def _marker_pk(task_id: str, dedupe_key: str) -> str:
    return f"dedupe#{len(task_id)}:{task_id}#{dedupe_key}"


def _entry(item: dict[str, Any]) -> LedgerEntry:
    return LedgerEntry(
        task_id=item["pk"]["S"],
        seq=int(item["sk"]["N"]),
        kind=EntryKind(item["kind"]["S"]),
        payload=loads(item["payload"]["S"]),
        dedupe_key=item["dedupe_key"]["S"] if "dedupe_key" in item else None,
        trace_id=item["trace_id"]["S"] if "trace_id" in item else None,
        recorded_at=datetime.fromisoformat(item["recorded_at"]["S"]),
    )


def _number(value: float) -> str:
    return str(Decimal(repr(float(value))))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = sqrt(sum(x * x for x in a)) * sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
