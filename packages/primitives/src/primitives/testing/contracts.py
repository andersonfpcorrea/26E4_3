from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pytest import fixture

from primitives.knowledge import Document
from primitives.ledger import EntryKind


class LedgerContract:
    """Behavioral suite every LedgerStore adapter must pass; subclasses override store."""

    @fixture
    def store(self) -> Any:
        """Provide a fresh, empty LedgerStore under test."""
        raise NotImplementedError

    def test_seq_is_gap_free_per_task(self, store: Any) -> None:
        for i in range(3):
            store.append("t1", EntryKind.MESSAGE, {"i": i})
        store.append("t2", EntryKind.MESSAGE, {})
        assert [e.seq for e in store.read("t1")] == [1, 2, 3]
        assert [e.seq for e in store.read("t2")] == [1]

    def test_duplicate_dedupe_key_returns_none(self, store: Any) -> None:
        assert store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="m1") is not None
        assert store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="m1") is None
        assert len(store.read("t1")) == 1

    def test_read_after_seq(self, store: Any) -> None:
        for _ in range(3):
            store.append("t1", EntryKind.MESSAGE, {})
        assert [e.seq for e in store.read("t1", after_seq=2)] == [3]

    def test_dedupe_key_is_scoped_per_task(self, store: Any) -> None:
        assert store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k") is not None
        assert store.append("t2", EntryKind.MESSAGE, {}, dedupe_key="k") is not None

    def test_find_returns_entry_by_dedupe_key(self, store: Any) -> None:
        entry = store.append("t1", EntryKind.POLICY, {"a": 1}, dedupe_key="k", trace_id="tr")
        assert store.find("t1", "k") == entry
        assert store.find("t1", "missing") is None
        assert store.find("other", "k") is None

    def test_read_unknown_task_is_empty(self, store: Any) -> None:
        assert store.read("nope") == []

    def test_task_ids_most_recently_written_first(self, store: Any) -> None:
        store.append("t1", EntryKind.MESSAGE, {})
        store.append("t2", EntryKind.MESSAGE, {})
        store.append("t3", EntryKind.MESSAGE, {})
        store.append("t1", EntryKind.MESSAGE, {})
        assert store.task_ids() == ["t1", "t3", "t2"]
        assert store.task_ids(limit=2) == ["t1", "t3"]

    def test_entry_carries_fields(self, store: Any) -> None:
        entry = store.append("t1", EntryKind.EFFECT_INTENT, {"x": 1}, trace_id="tr")
        assert entry.task_id == "t1"
        assert entry.kind == EntryKind.EFFECT_INTENT
        assert entry.payload == {"x": 1}
        assert entry.trace_id == "tr"
        assert entry.dedupe_key is None

    def test_concurrent_appends_are_gap_free(self, store: Any) -> None:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: store.append("t1", EntryKind.MESSAGE, {"i": i}), range(200)))
        assert [e.seq for e in store.read("t1")] == list(range(1, 201))

    def test_concurrent_duplicates_append_once(self, store: Any) -> None:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda _: store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k"),
                    range(50),
                )
            )
        assert sum(r is not None for r in results) == 1
        assert len(store.read("t1")) == 1

    def test_history_is_isolated_from_caller_mutation(self, store: Any) -> None:
        payload = {"nested": {"value": 1}}
        store.append("t1", EntryKind.MESSAGE, payload, dedupe_key="k")
        payload["nested"]["value"] = 2
        store.read("t1")[0].payload["nested"]["value"] = 3
        store.find("t1", "k").payload["nested"]["value"] = 4
        assert store.read("t1")[0].payload == {"nested": {"value": 1}}
        assert store.find("t1", "k").payload == {"nested": {"value": 1}}

    def test_written_tasks_are_open_most_recently_written_first(self, store: Any) -> None:
        store.append("t1", EntryKind.MESSAGE, {})
        store.append("t2", EntryKind.MESSAGE, {})
        store.append("t1", EntryKind.TASK_STATE, {"state": "completed"})
        assert store.open_task_ids() == ["t1", "t2"]
        assert store.open_task_ids(limit=1) == ["t1"]
        assert store.open_task_ids(limit=0) == []

    def test_close_task_at_its_last_seq_drops_it_from_the_open_tasks(self, store: Any) -> None:
        store.append("t1", EntryKind.MESSAGE, {})
        last = store.append("t1", EntryKind.MESSAGE, {})
        store.append("t2", EntryKind.MESSAGE, {})
        assert store.close_task("t1", last.seq)
        assert store.open_task_ids() == ["t2"]
        assert store.task_ids() == ["t2", "t1"]
        assert [e.seq for e in store.read("t1")] == [1, 2]

    def test_close_task_behind_a_later_write_keeps_it_open(self, store: Any) -> None:
        first = store.append("t1", EntryKind.MESSAGE, {})
        store.append("t1", EntryKind.MESSAGE, {})
        assert not store.close_task("t1", first.seq)
        assert store.open_task_ids() == ["t1"]

    def test_a_write_after_close_reopens_the_task(self, store: Any) -> None:
        entry = store.append("t1", EntryKind.MESSAGE, {})
        assert store.close_task("t1", entry.seq)
        assert store.close_task("t1", entry.seq)
        store.append("t1", EntryKind.MESSAGE, {})
        assert store.open_task_ids() == ["t1"]

    def test_a_duplicate_write_does_not_reopen_the_task(self, store: Any) -> None:
        entry = store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k")
        assert store.close_task("t1", entry.seq)
        assert store.append("t1", EntryKind.MESSAGE, {}, dedupe_key="k") is None
        assert store.open_task_ids() == []

    def test_close_unknown_task_is_refused(self, store: Any) -> None:
        assert not store.close_task("nope", 1)
        assert store.open_task_ids() == []

    def test_concurrent_closes_never_hide_a_later_write(self, store: Any) -> None:
        def write_then_close(i: int) -> tuple[int, bool]:
            entry = store.append("t1", EntryKind.MESSAGE, {"i": i})
            return entry.seq, store.close_task("t1", entry.seq)

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(write_then_close, range(40)))
        last = store.read("t1")[-1].seq
        closed_at_last = any(seq == last and closed for seq, closed in outcomes)
        assert ("t1" not in store.open_task_ids()) == closed_at_last

    def test_read_back_lists_newest_first_before_a_seq(self, store: Any) -> None:
        for i in range(5):
            store.append("t1", EntryKind.MESSAGE, {"i": i})
        store.append("t2", EntryKind.MESSAGE, {})
        assert [e.seq for e in store.read_back("t1")] == [5, 4, 3, 2, 1]
        assert [e.seq for e in store.read_back("t1", limit=2)] == [5, 4]
        assert [e.seq for e in store.read_back("t1", before_seq=4, limit=2)] == [3, 2]
        assert [e.seq for e in store.read_back("t1", before_seq=2)] == [1]
        assert store.read_back("t1", before_seq=1) == []
        assert store.read_back("t1", limit=0) == []
        assert store.read_back("nope") == []

    def test_read_back_entries_match_read(self, store: Any) -> None:
        store.append("t1", EntryKind.POLICY, {"nested": {"v": 1}}, dedupe_key="k", trace_id="tr")
        store.append("t1", EntryKind.MESSAGE, {})
        assert store.read_back("t1") == store.read("t1")[::-1]
        store.read_back("t1")[1].payload["nested"]["v"] = 2
        assert store.read("t1")[0].payload == {"nested": {"v": 1}}


class LeaseContract:
    """Behavioral suite every LeaseStore adapter must pass; subclasses override store."""

    @fixture
    def store(self) -> Any:
        """Provide a fresh, empty LeaseStore under test."""
        raise NotImplementedError

    def test_exclusive_until_expiry(self, store: Any) -> None:
        assert store.acquire("t1", "a", ttl_seconds=10, now=0)
        assert not store.acquire("t1", "b", ttl_seconds=10, now=5)
        assert store.acquire("t1", "b", ttl_seconds=10, now=11)

    def test_release_only_by_holder(self, store: Any) -> None:
        store.acquire("t1", "a", ttl_seconds=10, now=0)
        store.release("t1", "b")
        assert not store.acquire("t1", "b", ttl_seconds=10, now=1)
        store.release("t1", "a")
        assert store.acquire("t1", "b", ttl_seconds=10, now=1)

    def test_holder_can_renew(self, store: Any) -> None:
        assert store.acquire("t1", "a", ttl_seconds=10, now=0)
        assert store.acquire("t1", "a", ttl_seconds=10, now=5)
        assert not store.acquire("t1", "b", ttl_seconds=10, now=12)

    def test_expired_holder_release_keeps_new_holder(self, store: Any) -> None:
        assert store.acquire("t1", "a", ttl_seconds=10, now=0)
        assert store.acquire("t1", "b", ttl_seconds=10, now=11)
        store.release("t1", "a")
        assert not store.acquire("t1", "c", ttl_seconds=10, now=12)

    def test_leases_are_per_task(self, store: Any) -> None:
        assert store.acquire("t1", "a", ttl_seconds=10, now=0)
        assert store.acquire("t2", "b", ttl_seconds=10, now=0)


class KnowledgeContract:
    """Behavioral suite every KnowledgeStore adapter must pass; subclasses override store."""

    @fixture
    def store(self) -> Any:
        """Provide a fresh, empty KnowledgeStore under test."""
        raise NotImplementedError

    def test_relevant_document_ranks_first(self, store: Any) -> None:
        store.ingest(Document(id="r1", text="rollback the lambda alias to the previous version"))
        store.ingest(Document(id="r2", text="increase dynamodb write capacity when throttled"))
        assert store.search("how to roll back a bad deploy alias", k=1)[0].document_id == "r1"

    def test_filters_and_reingest_replace(self, store: Any) -> None:
        store.ingest(Document(id="r1", text="alpha", metadata={"kind": "runbook"}))
        store.ingest(Document(id="r1", text="beta", metadata={"kind": "postmortem"}))
        hits = store.search("beta", k=10, filters={"kind": "postmortem"})
        assert [h.document_id for h in hits] == ["r1"]
        assert store.search("alpha", k=10, filters={"kind": "runbook"}) == []

    def test_empty_and_oversized_k(self, store: Any) -> None:
        assert store.search("anything", k=3) == []
        store.ingest(Document(id="a", text="one"))
        assert len(store.search("one", k=50)) == 1

    def test_reingest_drops_stale_chunks(self, store: Any) -> None:
        old = "\n\n".join(["filler " * 100, "filler " * 100, "zebracrossing " + "filler " * 100])
        assert store.ingest(Document(id="d", text=old, metadata={"kind": "runbook"})) > 1
        assert store.ingest(Document(id="d", text="short", metadata={"kind": "runbook"})) == 1
        hits = [h for h in store.search("zebracrossing", k=50) if h.document_id == "d"]
        assert hits
        assert all("zebracrossing" not in h.text and "filler" not in h.text for h in hits)

    def test_results_ordered_by_descending_score(self, store: Any) -> None:
        store.ingest(Document(id="a", text="lambda alias rollback"))
        store.ingest(Document(id="b", text="lambda alias"))
        store.ingest(Document(id="c", text="dynamodb capacity"))
        scores = [h.score for h in store.search("lambda alias rollback", k=10)]
        assert scores == sorted(scores, reverse=True)

    def test_passage_carries_document_metadata(self, store: Any) -> None:
        store.ingest(Document(id="d", text="lambda alias", metadata={"kind": "runbook"}))
        assert store.search("lambda alias")[0].metadata == {"kind": "runbook"}
