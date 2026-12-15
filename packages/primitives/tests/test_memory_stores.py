import os
import subprocess
import sys

import pytest
from primitives.adapters.memory import (
    HashingEmbedder,
    InMemoryKnowledge,
    InMemoryLeases,
    InMemoryLedger,
)
from primitives.knowledge import Document, chunk
from primitives.testing.contracts import KnowledgeContract, LeaseContract, LedgerContract
from pytest import fixture


class TestInMemoryLedger(LedgerContract):
    @fixture
    def store(self) -> InMemoryLedger:
        return InMemoryLedger()


class TestInMemoryLeases(LeaseContract):
    @fixture
    def store(self) -> InMemoryLeases:
        return InMemoryLeases()


class TestInMemoryKnowledge(KnowledgeContract):
    @fixture
    def store(self) -> InMemoryKnowledge:
        return InMemoryKnowledge(HashingEmbedder())

    def test_ingest_returns_chunk_count(self, store: InMemoryKnowledge) -> None:
        text = "\n\n".join(["x" * 800, "y" * 800, "z" * 800])
        assert store.ingest(Document(id="d", text=text)) == 3

    def test_identical_text_scores_one(self, store: InMemoryKnowledge) -> None:
        store.ingest(Document(id="d", text="lambda alias"))
        assert store.search("lambda alias")[0].score == pytest.approx(1.0)

    @pytest.mark.parametrize("k", [0, -1])
    def test_non_positive_k_returns_nothing(self, store: InMemoryKnowledge, k: int) -> None:
        store.ingest(Document(id="a", text="one"))
        store.ingest(Document(id="b", text="two"))
        assert store.search("one", k=k) == []


class TestHashingEmbedder:
    def test_vectors_are_256_dim_and_normalized(self) -> None:
        vector = HashingEmbedder().embed(["roll back the alias"])[0]
        assert len(vector) == 256
        assert sum(v * v for v in vector) == pytest.approx(1.0)

    def test_is_deterministic_across_processes(self) -> None:
        code = (
            "from primitives.adapters.memory import HashingEmbedder;"
            "print(HashingEmbedder().embed(['roll back alias'])[0][:256])"
        )
        runs = {
            subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
                env={**os.environ, "PYTHONHASHSEED": str(seed)},
            ).stdout
            for seed in (1, 2)
        }
        assert len(runs) == 1

    def test_empty_text_is_zero_vector(self) -> None:
        assert HashingEmbedder().embed([""])[0] == [0.0] * 256


class TestChunk:
    def test_short_text_is_one_chunk(self) -> None:
        assert chunk("hello\n\nworld") == ["hello\n\nworld"]

    def test_paragraphs_pack_up_to_max_chars(self) -> None:
        assert chunk("aaaa\n\nbbbb\n\ncccc", max_chars=10, overlap=0) == ["aaaa\n\nbbbb", "cccc"]

    def test_long_paragraph_is_windowed_with_overlap(self) -> None:
        pieces = chunk("abcdefghij", max_chars=6, overlap=2)
        assert pieces == ["abcdef", "efghij"]

    def test_empty_text_has_no_chunks(self) -> None:
        assert chunk("") == []


def test_in_memory_knowledge_reads_back_a_document_and_lists_ids_by_prefix():
    from primitives.adapters.memory import InMemoryKnowledge as Store
    from primitives.knowledge import Document as Doc

    class _Flat:
        def embed(self, texts):
            return [[1.0] for _ in texts]

    store = Store(_Flat())
    store.ingest(Doc(id="agent/postmortem-a", text="one two", metadata={}))
    store.ingest(Doc(id="runbooks/x", text="three", metadata={}))
    assert store.ids("agent/postmortem-") == ["agent/postmortem-a"]
    assert "one" in (store.text("agent/postmortem-a") or "")
    assert store.text("missing") is None
