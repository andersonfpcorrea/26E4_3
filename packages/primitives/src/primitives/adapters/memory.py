from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import blake2b
from math import sqrt
from re import compile as compile_pattern
from threading import Lock
from typing import Any

from primitives.knowledge import Document, Embedder, Passage, chunk
from primitives.ledger import EntryKind, LedgerEntry

_TOKEN = compile_pattern(r"[a-z0-9]+")


class InMemoryLedger:
    """Thread-safe in-process LedgerStore, OpenTaskIndex and BackwardReader; writes are atomic.

    Payloads are copied on the way in and out, so no caller can rewrite recorded history.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[str, list[LedgerEntry]] = {}
        self._by_key: dict[tuple[str, str], LedgerEntry] = {}
        self._recency: dict[str, None] = {}
        self._closed: set[str] = set()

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
        with self._lock:
            if dedupe_key is not None and (task_id, dedupe_key) in self._by_key:
                return None
            entries = self._entries.setdefault(task_id, [])
            entry = LedgerEntry(
                task_id=task_id,
                seq=len(entries) + 1,
                kind=kind,
                payload=deepcopy(payload),
                dedupe_key=dedupe_key,
                trace_id=trace_id,
                recorded_at=datetime.now(UTC),
            )
            entries.append(entry)
            if dedupe_key is not None:
                self._by_key[(task_id, dedupe_key)] = entry
            self._recency.pop(task_id, None)
            self._recency[task_id] = None
            self._closed.discard(task_id)
            return _copy(entry)

    def read(self, task_id: str, after_seq: int = 0) -> list[LedgerEntry]:
        """Return the task's entries with seq greater than after_seq, in seq order."""
        with self._lock:
            return [_copy(e) for e in self._entries.get(task_id, []) if e.seq > after_seq]

    def read_back(
        self, task_id: str, before_seq: int | None = None, limit: int = 100
    ) -> list[LedgerEntry]:
        """Return up to limit of the task's entries with seq below before_seq, newest first."""
        with self._lock:
            entries = self._entries.get(task_id, [])
            end = len(entries) if before_seq is None else max(min(before_seq - 1, len(entries)), 0)
            start = max(end - max(limit, 0), 0)
            return [_copy(e) for e in reversed(entries[start:end])]

    def find(self, task_id: str, dedupe_key: str) -> LedgerEntry | None:
        """Return the task's entry recorded under dedupe_key, or None."""
        with self._lock:
            entry = self._by_key.get((task_id, dedupe_key))
        return _copy(entry) if entry is not None else None

    def task_ids(self, limit: int = 100) -> list[str]:
        """Return up to limit task ids, the most recently written first."""
        with self._lock:
            return list(reversed(self._recency))[: max(limit, 0)]

    def open_task_ids(self, limit: int = 100) -> list[str]:
        """Return up to limit tasks written since they were last closed, most recent first."""
        with self._lock:
            opened = [task_id for task_id in reversed(self._recency) if task_id not in self._closed]
            return opened[: max(limit, 0)]

    def close_task(self, task_id: str, seq: int) -> bool:
        """Close the task unless an entry was written after seq; False when it was."""
        with self._lock:
            entries = self._entries.get(task_id)
            if not entries or len(entries) != seq:
                return False
            self._closed.add(task_id)
            return True


class InMemoryLeases:
    """Thread-safe in-process LeaseStore keyed by task id, with caller-supplied clock."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._leases: dict[str, tuple[str, float]] = {}

    def acquire(self, task_id: str, holder: str, ttl_seconds: float, now: float) -> bool:
        """Claim the task when unclaimed, expired, or already held by holder."""
        with self._lock:
            current = self._leases.get(task_id)
            if current is not None:
                current_holder, expires_at = current
                if current_holder != holder and now < expires_at:
                    return False
            self._leases[task_id] = (holder, now + ttl_seconds)
            return True

    def release(self, task_id: str, holder: str) -> None:
        """Drop the lease when holder owns it; otherwise do nothing."""
        with self._lock:
            current = self._leases.get(task_id)
            if current is not None and current[0] == holder:
                del self._leases[task_id]


class HashingEmbedder:
    """Deterministic bag-of-words embedder hashing tokens into 256 L2-normalized dimensions.

    Uses a stable digest, so vectors are identical across processes and runs.
    """

    DIMENSIONS = 256

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalized term-count vector per text; empty text yields zeros."""
        return [self._vectorize(text) for text in texts]

    def _vectorize(self, text: str) -> list[float]:
        vector = [0.0] * self.DIMENSIONS
        for token in _TOKEN.findall(text.lower()):
            digest = blake2b(token.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.DIMENSIONS] += 1.0
        norm = sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector


class InMemoryKnowledge:
    """Thread-safe in-process KnowledgeStore ranking chunks by cosine similarity."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._lock = Lock()
        self._chunks: dict[str, list[tuple[str, list[float]]]] = {}
        self._metadata: dict[str, dict[str, str]] = {}

    def ingest(self, document: Document) -> int:
        """Chunk and embed the document, replacing any earlier version; return the chunk count."""
        texts = chunk(document.text)
        vectors = self._embedder.embed(texts)
        with self._lock:
            self._chunks[document.id] = list(zip(texts, vectors, strict=True))
            self._metadata[document.id] = dict(document.metadata)
        return len(texts)

    def ids(self, prefix: str = "") -> list[str]:
        """The ids of the documents held whose id starts with prefix."""
        with self._lock:
            return [doc_id for doc_id in self._chunks if doc_id.startswith(prefix)]

    def text(self, document_id: str) -> str | None:
        """A held document's chunks joined back in order, or None when it is not held."""
        with self._lock:
            chunks = self._chunks.get(document_id)
        return "".join(text for text, _ in chunks) if chunks is not None else None

    def search(
        self, query: str, k: int = 5, filters: Mapping[str, str] | None = None
    ) -> list[Passage]:
        """Return the top k chunks by cosine similarity among documents matching all filters."""
        if k <= 0:
            return []
        query_vector = self._embedder.embed([query])[0]
        with self._lock:
            candidates = [
                (doc_id, text, vector, self._metadata[doc_id])
                for doc_id, chunks in self._chunks.items()
                if all(
                    self._metadata[doc_id].get(key) == value
                    for key, value in (filters or {}).items()
                )
                for text, vector in chunks
            ]
        scored = [
            Passage(
                document_id=doc_id,
                text=text,
                score=_cosine(query_vector, vector),
                metadata=metadata,
            )
            for doc_id, text, vector, metadata in candidates
        ]
        scored.sort(key=lambda passage: passage.score, reverse=True)
        return scored[:k]


def _copy(entry: LedgerEntry) -> LedgerEntry:
    return entry.model_copy(update={"payload": deepcopy(entry.payload)})


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = sqrt(sum(x * x for x in a)) * sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
