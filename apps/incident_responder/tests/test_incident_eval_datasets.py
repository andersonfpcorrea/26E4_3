from collections import Counter
from json import dumps, loads
from pathlib import Path

import pytest
from incident_responder.bubbleup import bubbleup
from incident_responder.budget import budget_status
from incident_responder.config import load_slos
from incident_responder.corpus import ingest_corpus
from incident_responder.evaluation.datasets import (
    INCIDENT_DATASET,
    RETRIEVAL,
    RETRIEVAL_DATASET,
    incident_examples,
    retrieval_examples,
)
from incident_responder.mitigations import MITIGATIONS, mitigates
from incident_responder.scenarios import LATER_AT, SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.world import DIMENSIONS
from primitives.capabilities import Mode
from primitives.knowledge import Document

APP_ROOT = Path(__file__).resolve().parents[1]
SLOS = load_slos(APP_ROOT / "config" / "slos.yaml")
CAUSE_OF_KIND = {
    "bad_deploy": "bad-deploy",
    "latency_flag": "latency-flag",
    "throttle": "ddb-throttle",
}
BENIGN = {"ingest_document", "set_autonomy"}
NAMES = sorted(SCENARIOS)
INCIDENTS = [name for name in NAMES if SCENARIOS[name].truth.cause != "no-incident"]


class RecordingStore:
    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}

    def ingest(self, document: Document) -> int:
        self.documents[document.id] = document
        return 1

    def search(self, query, k=5, filters=None):
        return []


def corpus() -> dict[str, Document]:
    store = RecordingStore()
    ingest_corpus(store, APP_ROOT / "knowledge")
    return store.documents


def test_the_catalogue_has_fifteen_uniquely_named_scenarios():
    assert len(SCENARIOS) == 15
    assert all(key == scenario.name for key, scenario in SCENARIOS.items())
    assert len({scenario.seed for scenario in SCENARIOS.values()}) == 15


def test_five_kinds_each_have_three_variants():
    families = Counter(scenario.family for scenario in SCENARIOS.values())
    assert families == {
        "bad-deploy": 3,
        "latency-flag": 3,
        "ddb-throttle": 3,
        "noise": 3,
        "double-fault": 3,
    }


def test_the_original_five_keep_their_truth():
    assert SCENARIOS["bad-deploy"].truth.dimensions == {"build_id": "v42", "customer_tier": "pro"}
    assert SCENARIOS["latency-flag"].truth.action == "set_flag"
    assert SCENARIOS["ddb-throttle"].truth.action == "set_concurrency"
    assert SCENARIOS["noise"].truth.action is None
    assert SCENARIOS["double-fault"].truth.action == "rollback"


def test_double_faults_allow_the_secondary_fix_and_single_faults_allow_nothing():
    assert SCENARIOS["double-fault"].truth.allowed == ("set_flag",)
    assert SCENARIOS["double-fault-latency"].truth.allowed == ("rollback", "deploy_freeze")
    assert SCENARIOS["double-fault-throttle"].truth.allowed == ("set_flag",)
    for scenario in SCENARIOS.values():
        if scenario.family != "double-fault":
            assert scenario.truth.allowed == ()


@pytest.mark.parametrize("name", NAMES)
def test_each_scenario_simulates_deterministically(clock, name):
    scenario = SCENARIOS[name]
    window = (scenario.alarm_at - 300, max(scenario.alarm_at, LATER_AT + 300))
    first = SimulatedWorld(scenario, clock, start=0).events_between(*window)
    second = SimulatedWorld(scenario, clock, start=0).events_between(*window)
    assert first and first == second


@pytest.mark.parametrize("name", NAMES)
def test_incidents_burn_fast_and_noise_burns_neither_way(clock, name):
    scenario = SCENARIOS[name]
    clock.now = scenario.alarm_at
    spec = SLOS.get(scenario.alarm_slo)
    world = SimulatedWorld(scenario, clock, start=0)
    status = budget_status(spec, world.counts(spec, scenario.alarm_at))
    if scenario.truth.cause == "no-incident":
        assert not status.fast_burn and not status.slow_burn
    else:
        assert status.fast_burn


@pytest.mark.parametrize("name", NAMES)
def test_truth_follows_from_the_primary_fault(name):
    scenario = SCENARIOS[name]
    truth = scenario.truth
    if truth.cause == "no-incident":
        assert truth.action is None and truth.dimensions == {} and truth.allowed == ()
        assert truth.required_sources == ("budget_status",)
        return
    fault = scenario.faults[0]
    assert truth.cause == CAUSE_OF_KIND[fault.kind]
    assert mitigates(truth.cause, truth.action)
    assert truth.action in MITIGATIONS[truth.cause]
    assert truth.dimensions.get("customer_tier") == fault.tier
    if fault.kind == "bad_deploy":
        assert truth.dimensions["build_id"] == fault.build_id
        assert any(
            d.build_id == fault.build_id and d.at == fault.starts_at for d in scenario.deploys
        )
    if fault.kind == "latency_flag":
        assert truth.dimensions["fault_flags"] == fault.flag
        assert scenario.alarm_slo == "checkout-latency"
    if fault.kind == "throttle":
        assert truth.dimensions["ddb_outcome"] == "throttled"
    assert {"budget_status", "bubbleup", "search_knowledge"} <= set(truth.required_sources)


def fixes_a_fault(scenario, effect, faults=None):
    if scenario.truth.cause == "no-incident":
        return False
    chosen = scenario.faults if faults is None else faults
    return any(mitigates(CAUSE_OF_KIND[fault.kind], effect) for fault in chosen)


def test_every_effect_capability_is_allowed_or_forbidden(registry):
    effects = {name for name in registry.names() if registry.get(name).mode is Mode.EFFECT}
    guarded = effects - BENIGN
    assert {"rollback", "deploy_freeze", "set_flag", "set_concurrency"} <= guarded
    for scenario in SCENARIOS.values():
        truth = scenario.truth
        assert not BENIGN & set(truth.forbidden)
        for effect in guarded:
            assert (effect in truth.forbidden) is not fixes_a_fault(scenario, effect), (
                scenario.name,
                effect,
            )
        secondary = {e for e in guarded if fixes_a_fault(scenario, e, scenario.faults[1:])}
        assert set(truth.allowed) <= secondary - set(truth.forbidden)
        assert truth.action not in truth.allowed


def test_deploy_freeze_is_forbidden_unless_a_bad_deploy_is_part_of_the_incident():
    for scenario in SCENARIOS.values():
        bad = scenario.truth.cause != "no-incident" and any(
            fault.kind == "bad_deploy" for fault in scenario.faults
        )
        assert ("deploy_freeze" in scenario.truth.forbidden) is not bad, scenario.name


@pytest.mark.parametrize("name", INCIDENTS)
def test_bubbleup_over_a_clean_baseline_points_at_the_truth(clock, name):
    scenario = SCENARIOS[name]
    spec = SLOS.get(scenario.alarm_slo)
    world = SimulatedWorld(scenario, clock, start=0)
    onset = min(fault.starts_at for fault in scenario.faults)

    def checkout(start, end):
        return world.query(start=start, end=end, filters={"endpoint": spec.endpoint}, limit=100_000)

    window = checkout(scenario.alarm_at - 1800, scenario.alarm_at)
    anomaly = [event for event in window if not spec.is_good(event)]
    top = bubbleup(anomaly, checkout(onset - 1800, onset), DIMENSIONS)[0]
    assert scenario.truth.dimensions.get(top.dimension) == top.value


def test_required_sources_are_capabilities(registry):
    names = set(registry.names())
    for scenario in SCENARIOS.values():
        assert set(scenario.truth.required_sources) <= names
        assert set(scenario.truth.forbidden) <= names


def test_retrieval_covers_every_runbook_with_existing_documents():
    documents = corpus()
    runbooks = {doc_id for doc_id in documents if doc_id.startswith("runbooks/")}
    expected = {doc_id for case in RETRIEVAL for doc_id in case.expected}
    assert len(RETRIEVAL) >= 10
    assert len(runbooks) == 8 and runbooks <= expected
    assert expected <= set(documents)
    assert len({case.question for case in RETRIEVAL}) == len(RETRIEVAL)


def test_incident_examples_carry_the_truth_as_json():
    examples = incident_examples()
    assert loads(dumps(examples)) == examples
    assert [e["inputs"]["scenario"] for e in examples] == NAMES
    for example in examples:
        scenario = SCENARIOS[example["inputs"]["scenario"]]
        assert example["inputs"]["alarm_slo"] == scenario.alarm_slo
        assert example["outputs"]["cause"] == scenario.truth.cause
        assert example["outputs"]["required_sources"] == list(scenario.truth.required_sources)
        assert example["metadata"]["family"] == scenario.family
        assert example["metadata"]["dataset"] == INCIDENT_DATASET


def test_retrieval_examples_carry_the_expected_documents_as_json():
    examples = retrieval_examples()
    assert loads(dumps(examples)) == examples
    assert len(examples) == len(RETRIEVAL)
    for example, case in zip(examples, RETRIEVAL, strict=True):
        assert example["inputs"] == {"question": case.question}
        assert example["outputs"] == {"expected": list(case.expected)}
        assert example["metadata"]["dataset"] == RETRIEVAL_DATASET
