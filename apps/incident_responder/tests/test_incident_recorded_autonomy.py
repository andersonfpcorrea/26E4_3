from incident_responder.incidents import recorded_autonomy
from primitives.adapters.memory import InMemoryLedger
from primitives.ledger import EntryKind
from primitives_aws.telegram import COMMAND_TASK


def _status(ledger, count):
    for i in range(count):
        ledger.append(COMMAND_TASK, EntryKind.MESSAGE, {"command": "status", "i": i})


def test_recorded_autonomy_reads_back_only_to_the_latest_change(monkeypatch):
    ledger = InMemoryLedger()
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "cautious"})
    _status(ledger, 300)
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "balanced"})
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"autonomy": "reckless"})
    ledger.append(COMMAND_TASK, EntryKind.POLICY, {"refusal": "unknown-profile"})
    _status(ledger, 5)
    fetched = []
    read_back = ledger.read_back

    def spy(task_id, before_seq=None, limit=100):
        page = read_back(task_id, before_seq, limit)
        fetched.extend(page)
        return page

    monkeypatch.setattr(ledger, "read_back", spy)
    monkeypatch.setattr(ledger, "read", None)
    assert recorded_autonomy(ledger) == "balanced"
    assert len(fetched) < 100


def test_recorded_autonomy_is_none_before_any_change():
    ledger = InMemoryLedger()
    assert recorded_autonomy(ledger) is None
    _status(ledger, 3)
    assert recorded_autonomy(ledger) is None
