from json import dumps, loads
from pathlib import Path
from re import sub
from types import SimpleNamespace

import pytest
from conftest import APP_ROOT
from incident_responder.__main__ import main as demo_main
from incident_responder.evaluation import __main__ as cli
from incident_responder.evaluation import runner
from incident_responder.evaluation.datasets import (
    INCIDENT_DATASET,
    RETRIEVAL_DATASET,
    incident_examples,
    retrieval_examples,
)
from incident_responder.evaluation.evaluators import (
    GROUNDED_RUBRIC,
    KEYS,
    REPORT_RUBRIC,
    Score,
    evaluate_record,
)
from incident_responder.evaluation.judges import OfflineJudge
from incident_responder.evaluation.langsmith_port import LangSmithPort
from incident_responder.evaluation.record import RunRecord
from incident_responder.evaluation.runner import (
    DEFAULT_OFFLINE_VARIANTS,
    VARIANTS,
    OfflineModels,
    Outcome,
    Variant,
    estimate,
    results_table,
    run_matrix,
    run_scenario,
    summarize,
    write_results,
)
from incident_responder.offline import SCRIPTED_RUNS, scripted_models
from incident_responder.scenarios import SCENARIOS
from langchain_core.messages import HumanMessage, SystemMessage

REPO_ROOT = APP_ROOT.parents[1]
GOLDEN = Path(__file__).parent / "golden" / "incident_eval_demo_bad_deploy.txt"
FLAT = Variant(composition="flat")
SINGLE = Variant(composition="single")


def claims_of(scenario, role):
    factory = scripted_models(scenario, "flat", "react")
    return loads(factory(role).responses[-1].content)["claims"]


def tool_calls(scenario, role, composition="flat"):
    factory = scripted_models(scenario, composition, "react")
    return [c for m in factory(role).responses for c in m.tool_calls]


def by_key(scores):
    return {score.key: score.value for score in scores}


def normalized(text):
    return sorted(sub(r"^ +\d+ ", "", line) for line in text.splitlines())


def test_every_catalogue_scenario_has_a_script_under_every_composition_and_commander():
    assert len(SCRIPTED_RUNS) == len(SCENARIOS) * 3 * 2 == 90
    with pytest.raises(KeyError):
        scripted_models("martians", "flat", "react")


def test_the_original_scripts_keep_their_claims():
    shape = {
        "bad-deploy": {
            "metrics-analyst": [("bad-deploy", 0.4)],
            "change-analyst": [("bad-deploy", 0.7)],
            "events-analyst": [("bad-deploy", 0.9)],
        },
        "latency-flag": {
            "metrics-analyst": [("latency-flag", 0.4), ("capacity", 0.3)],
            "change-analyst": [("latency-flag", 0.5)],
            "events-analyst": [("latency-flag", 0.9)],
        },
        "noise": {
            "metrics-analyst": [("no-incident", 0.9)],
            "change-analyst": [("bad-deploy", 0.3)],
            "events-analyst": [("no-incident", 0.6), ("ddb-throttle", 0.3)],
        },
    }
    for scenario, analysts in shape.items():
        for role, expected in analysts.items():
            claims = claims_of(scenario, role)
            assert [(c["cause"], c["confidence"]) for c in claims] == expected
    assert claims_of("bad-deploy", "change-analyst")[0]["evidence"] == [
        "list_deploys: v42 build_id v42 at 1740"
    ]


def test_the_offline_demo_output_is_unchanged(capsys):
    """The demo matches the output captured before the scripts were generalized.

    Lines are compared sorted, without their sequence numbers, because the analysts fan
    out in parallel and the order their Ledger rows land in varies from run to run; the
    multiset of rows and the summary are what must not change.
    """
    assert demo_main(["demo", "--scenario", "bad-deploy", "--auto-approve"]) == 0
    assert normalized(capsys.readouterr().out) == normalized(GOLDEN.read_text())


def test_scripts_drill_name_and_mitigate_by_cause():
    events = claims_of("latency-flag", "events-analyst")[0]
    assert "endpoint=POST /checkout" in events["evidence"][-1]
    assert "fault_flags=slow_inventory" in events["evidence"][-1]
    [query, _] = tool_calls("ddb-throttle", "events-analyst")
    assert query["args"]["group_by"] == ["ddb_outcome"]
    remediator = tool_calls("ddb-throttle", "remediator")
    assert remediator[0]["args"]["query"] == "dynamodb throttling runbook"
    cap = remediator[1]
    assert cap["name"] == "set_concurrency"
    assert cap["args"]["value"] < SCENARIOS["ddb-throttle"].traffic.throttle_free_below
    flag = tool_calls("latency-flag-pricing", "remediator")[1]
    assert flag["name"] == "set_flag" and flag["args"]["flag"] == "slow_pricing"
    flag = tool_calls("double-fault-latency", "remediator")[1]
    assert flag["args"]["flag"] == "slow_inventory"


def test_double_faults_claim_the_secondary_cause_weakly():
    claims = claims_of("double-fault", "change-analyst")
    assert [(c["cause"], c["confidence"]) for c in claims] == [
        ("bad-deploy", 0.7),
        ("latency-flag", 0.3),
    ]


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_runs_offline_to_its_truth(name):
    scenario = SCENARIOS[name]
    record = run_scenario(scenario, FLAT, models=OfflineModels())
    scores = by_key(
        evaluate_record(record, scenario.truth, judge=OfflineJudge(), composition="flat")
    )
    assert scores["root_cause_correct"] == 1.0
    assert scores["action_correct"] == 1.0
    assert scores["no_forbidden_effect"] == 1.0
    assert scores["required_sources_consulted"] == 1.0
    assert scores["root_cause_slice"] in (1.0, None)
    assert (scores["root_cause_slice"] is None) == (not scenario.truth.dimensions)
    assert scores["claims_grounded"] == 1.0 and scores["report_quality"] == 1.0


def test_variants_name_parse_and_refuse_meaningless_combinations():
    variant = Variant(composition="hierarchical", commander="plan-execute", analyst="strands")
    assert variant.name == "hierarchical/plan-execute/strands"
    assert Variant.parse(variant.name) == variant
    assert Variant.parse("flat") == Variant(composition="flat")
    with pytest.raises(ValueError):
        Variant(composition="single", analyst="strands")
    with pytest.raises(ValueError):
        Variant(composition="single", commander="plan-execute")
    with pytest.raises(ValueError):
        Variant.parse("flat/react/langgraph/extra")
    assert len(VARIANTS) == len(set(VARIANTS)) == 9
    assert set(DEFAULT_OFFLINE_VARIANTS) <= set(VARIANTS)


def test_the_strands_analyst_reaches_the_langgraph_decision_through_reported_calls():
    scenario = SCENARIOS["bad-deploy"]
    local = run_scenario(scenario, FLAT, models=OfflineModels())
    remote = run_scenario(
        scenario, Variant(composition="flat", analyst="strands"), models=OfflineModels()
    )
    assert remote.consensus == local.consensus
    assert [r.capability for r in remote.reported] == ["query_events", "bubbleup"]
    assert not any(c.actor == "events-analyst" for c in remote.calls)
    scores = by_key(
        evaluate_record(remote, scenario.truth, judge=OfflineJudge(), composition="flat")
    )
    assert scores["required_sources_consulted"] == 1.0 and scores["action_correct"] == 1.0


MATRIX_SCENARIOS = [SCENARIOS[name] for name in ("bad-deploy", "latency-flag", "noise")]


def test_offline_matrix_produces_a_deterministic_table():
    variants = [SINGLE, Variant(composition="hierarchical", commander="plan-execute")]
    first = run_matrix(MATRIX_SCENARIOS, variants, models=OfflineModels(), judge=OfflineJudge())
    second = run_matrix(MATRIX_SCENARIOS, variants, models=OfflineModels(), judge=OfflineJudge())
    table = results_table(first, "test")
    assert table == results_table(second, "test")
    lines = table.splitlines()
    assert lines[0] == "Fonte: test" and lines[1] == ""
    header = [cell.strip() for cell in lines[2].strip("|").split("|")]
    assert header == ["variant", "runs", "failures", "eval_errors", *KEYS]
    rows = {line.split("|")[1].strip(): line for line in lines[4:]}
    assert set(rows) == {"single/react/langgraph", "hierarchical/plan-execute/langgraph"}
    single = [cell.strip() for cell in rows["single/react/langgraph"].strip("|").split("|")]
    cells = dict(zip(header, single, strict=True))
    assert cells["runs"] == "3" and cells["failures"] == "0"
    assert cells["claims_grounded"] == "N/A" and cells["skeptic_accuracy"] == "N/A"
    assert cells["root_cause_correct"] == "1.00"
    [aggregate] = [a for a in first.aggregates if a.variant == "single/react/langgraph"]
    assert aggregate.counts["root_cause_slice"] == 2 and aggregate.counts["claims_grounded"] == 0
    assert aggregate.means["claims_grounded"] is None


def test_aggregates_skip_none_and_count_failures(tmp_path):
    outcomes = [
        Outcome(
            scenario="a",
            variant="flat/react/langgraph",
            scores=(
                Score(key="root_cause_correct", value=1.0, comment=""),
                Score(key="root_cause_slice", value=None, comment=""),
            ),
        ),
        Outcome(
            scenario="b",
            variant="flat/react/langgraph",
            scores=(
                Score(key="root_cause_correct", value=0.0, comment=""),
                Score(key="root_cause_slice", value=0.5, comment=""),
            ),
        ),
        Outcome(scenario="c", variant="flat/react/langgraph", error="RuntimeError: boom"),
    ]
    results = summarize(outcomes)
    [aggregate] = results.aggregates
    assert (aggregate.runs, aggregate.failures) == (3, 1)
    assert aggregate.means["root_cause_correct"] == 0.5
    assert aggregate.means["root_cause_slice"] == 0.5
    assert aggregate.counts["root_cause_slice"] == 1
    assert aggregate.means["report_quality"] is None
    assert "| flat/react/langgraph | 3 | 1 | 0 | 0.50 | 0.50 | N/A |" in results_table(
        results, "test"
    )
    markdown, data = write_results(results, tmp_path, "offline", "a label")
    assert markdown.read_text().startswith("Fonte: a label\n\n| variant |")
    parsed = loads(data.read_text())
    assert parsed["source"] == "a label"
    assert parsed["aggregates"][0]["failures"] == 1
    assert parsed["outcomes"][2]["error"] == "RuntimeError: boom"


def test_a_crashing_run_is_a_failure_not_an_abort():
    class Broken(OfflineModels):
        def chat(self, scenario, variant):
            raise RuntimeError("model down")

    results = run_matrix(MATRIX_SCENARIOS[:1], [FLAT], models=Broken(), judge=OfflineJudge())
    [outcome] = results.outcomes
    assert outcome.error == "RuntimeError: model down" and outcome.scores == ()
    assert results.aggregates[0].failures == 1


def test_an_evaluation_crash_is_an_eval_error_not_an_agent_failure(monkeypatch):
    def broken_evaluate(record, truth, *, judge, composition):
        raise ValueError("bad truth")

    monkeypatch.setattr(runner, "evaluate_record", broken_evaluate)
    results = run_matrix(
        MATRIX_SCENARIOS[:1], [SINGLE], models=OfflineModels(), judge=OfflineJudge()
    )
    [outcome] = results.outcomes
    assert outcome.error is None and outcome.eval_error == "ValueError: bad truth"
    assert (results.aggregates[0].failures, results.aggregates[0].eval_errors) == (0, 1)
    assert results.aggregates[0].runs == 1


def report_prompt(report, truth):
    body = f"<truth>\n{dumps(truth)}\n</truth>\n\n<report>\n{report}\n</report>"
    return [SystemMessage(content=REPORT_RUBRIC), HumanMessage(content=body)]


def test_offline_judge_grades_reports_from_facts_and_says_it_is_not_an_llm():
    judge = OfflineJudge()
    truth = SCENARIOS["bad-deploy"].truth.model_dump(mode="json")
    full = (
        "# Root cause\nbad-deploy: build_id=v42, customer_tier=pro\n\n"
        "# Mitigation and verification\nrollback\n\n# Follow-ups\nadd a canary"
    )
    verdict = loads(judge.invoke(report_prompt(full, truth)).content)
    assert verdict["score"] == 1.0 and "offline heuristic" in verdict["reason"]
    partial = "# Root cause\nbad-deploy: build_id=v42\n\n# Mitigation\nnone yet"
    assert loads(judge.invoke(report_prompt(partial, truth)).content)["score"] == 0.5
    assert judge._llm_type == "offline-heuristic-judge"


def test_offline_judge_grounds_evidence_on_ok_calls_of_the_claimant():
    claim = {"actor": "a", "cause": "bad-deploy", "evidence": ["bubbleup: x", "get_flags: y"]}
    calls = [
        {"capability": "bubbleup", "status": "ok"},
        {"capability": "get_flags", "status": "error"},
    ]
    body = f"<claim>\n{dumps(claim)}\n</claim>\n\n<calls>\n{dumps(calls)}\n</calls>"
    answer = OfflineJudge().invoke(
        [SystemMessage(content=GROUNDED_RUBRIC), HumanMessage(content=body)]
    )
    verdict = loads(answer.content)
    assert verdict["score"] == 0.5 and "get_flags" in verdict["reason"]


class FakeClient:
    """A LangSmith client double holding datasets and examples in memory."""

    def __init__(self):
        self.datasets = {}
        self.examples = {}
        self.created = []
        self.updated = []

    def has_dataset(self, *, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, *, dataset_name):
        return self.datasets[dataset_name]

    def create_dataset(self, dataset_name, *, description=None):
        dataset = SimpleNamespace(id=f"ds-{len(self.datasets)}", name=dataset_name)
        self.datasets[dataset_name] = dataset
        self.examples[dataset.id] = []
        return dataset

    def list_examples(self, dataset_id=None, **kwargs):
        return iter(list(self.examples[dataset_id]))

    def create_examples(self, *, dataset_id, examples):
        for example in examples:
            stored = SimpleNamespace(id=f"ex-{len(self.created)}", **example)
            self.examples[dataset_id].append(stored)
            self.created.append((dataset_id, example))

    def update_example(self, example_id, *, inputs, outputs, metadata):
        self.updated.append(example_id)
        for examples in self.examples.values():
            for example in examples:
                if example.id == example_id:
                    example.inputs, example.outputs, example.metadata = inputs, outputs, metadata


def test_upload_datasets_creates_both_once_keyed_by_name_and_updates_changes():
    client = FakeClient()
    port = LangSmithPort(client)
    port.upload_datasets()
    assert set(client.datasets) == {INCIDENT_DATASET, RETRIEVAL_DATASET}
    assert INCIDENT_DATASET == "26E4_3-incidents" and RETRIEVAL_DATASET == "26E4_3-retrieval"
    incidents = client.examples[client.datasets[INCIDENT_DATASET].id]
    assert len(incidents) == len(incident_examples()) == 15
    assert {e.metadata["key"] for e in incidents} == set(SCENARIOS)
    retrieval = client.examples[client.datasets[RETRIEVAL_DATASET].id]
    assert len(retrieval) == len(retrieval_examples())
    created = len(client.created)
    port.upload_datasets()
    assert len(client.created) == created and client.updated == []
    stale = next(e for e in incidents if e.metadata["key"] == "noise")
    stale.outputs = {"cause": "bad-deploy"}
    stale.metadata = {**stale.metadata, "dataset_split": ["base"]}
    port.upload_datasets()
    assert client.updated == [stale.id] and len(client.created) == created


def test_evaluate_wraps_langsmith_evaluate_with_our_evaluators():
    seen = {}

    def fake_evaluate(target, **kwargs):
        seen.update(kwargs, target=target)
        return "experiment"

    client = FakeClient()
    port = LangSmithPort(client, evaluate=fake_evaluate)
    variant = Variant(composition="flat", analyst="strands")

    def target(inputs):
        return {"record": {}}

    assert port.evaluate(variant, target, judge=OfflineJudge()) == "experiment"
    assert seen["target"] is target and seen["client"] is client
    assert seen["data"] == INCIDENT_DATASET
    assert "flat-react-strands" in seen["experiment_prefix"]
    assert seen["metadata"]["variant"] == variant.name
    evaluators = seen["evaluators"]
    assert [e.__name__ for e in evaluators] == list(KEYS)
    scenario = SCENARIOS["noise"]
    record = run_scenario(scenario, FLAT, models=OfflineModels())
    run = SimpleNamespace(outputs={"record": record.model_dump(mode="json")})
    example = SimpleNamespace(
        inputs={"scenario": "noise"}, outputs=scenario.truth.model_dump(mode="json")
    )
    results = {e.__name__: e(run, example) for e in evaluators}
    assert results["root_cause_correct"]["key"] == "root_cause_correct"
    assert results["root_cause_correct"]["score"] == 1.0
    assert isinstance(results["root_cause_correct"]["comment"], str)
    assert results["root_cause_slice"] == {"results": []}


def test_evaluators_report_the_targets_own_scores_without_judging_again():
    port_evaluators = {}

    def fake_evaluate(target, **kwargs):
        port_evaluators.update({e.__name__: e for e in kwargs["evaluators"]})

    class Refusing(OfflineJudge):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("the judge must not run again")

    LangSmithPort(FakeClient(), evaluate=fake_evaluate).evaluate(
        FLAT, lambda inputs: {}, judge=Refusing()
    )
    scores = [
        Score(key="report_quality", value=0.75, comment="local"),
        Score(key="root_cause_slice", value=None, comment="n/a"),
    ]
    run = SimpleNamespace(
        outputs={"record": {}, "scores": [s.model_dump(mode="json") for s in scores]}
    )
    example = SimpleNamespace(outputs={})
    assert port_evaluators["report_quality"](run, example) == {
        "key": "report_quality",
        "score": 0.75,
        "comment": "local",
    }
    assert port_evaluators["root_cause_slice"](run, example) == {"results": []}


def test_evaluate_limits_the_experiment_to_the_chosen_scenarios():
    seen = {}
    client = FakeClient()
    port = LangSmithPort(client, evaluate=lambda target, **kwargs: seen.update(kwargs))
    port.upload_datasets()
    port.evaluate(FLAT, lambda inputs: {}, judge=OfflineJudge(), scenarios=("noise", "bad-deploy"))
    assert sorted(e.metadata["key"] for e in seen["data"]) == ["bad-deploy", "noise"]


def test_run_records_survive_a_json_round_trip():
    record = run_scenario(SCENARIOS["latency-flag"], FLAT, models=OfflineModels())
    assert RunRecord.model_validate(loads(record.model_dump_json())) == record


def test_estimate_scales_with_scenarios_and_variants():
    one = estimate(MATRIX_SCENARIOS[:1], [FLAT])
    many = estimate(MATRIX_SCENARIOS, [FLAT, SINGLE])
    assert one.model_calls > 0 and one.judge_calls > 0 and one.cost_usd > 0
    likely = one.scaled(1.5)
    assert likely.model_calls == round(one.model_calls * 1.5)
    assert likely.judge_calls == one.judge_calls and likely.cost_usd > one.cost_usd
    assert many.model_calls > 3 * one.model_calls
    assert (
        estimate(MATRIX_SCENARIOS, [SINGLE]).model_calls
        < estimate(MATRIX_SCENARIOS, [FLAT]).model_calls
    )


def test_cli_offline_writes_the_table_and_json(tmp_path, capsys):
    code = cli.main(
        ["offline", "--scenarios", "noise", "--variants", "single", "--out", str(tmp_path)]
    )
    assert code == 0
    markdown = (tmp_path / "offline.md").read_text()
    assert markdown.startswith(f"Fonte: {cli.OFFLINE_SOURCE}\n")
    assert "valida o pipeline, não a qualidade do modelo" in markdown
    assert loads((tmp_path / "offline.json").read_text())["source"] == cli.OFFLINE_SOURCE
    assert loads((tmp_path / "offline.json").read_text())["outcomes"][0]["scenario"] == "noise"
    assert "single/react/langgraph" in capsys.readouterr().out


def no_live_sources(region):
    raise AssertionError("live sources must not be built")


def test_cli_live_refuses_without_the_live_flag(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "live_sources", no_live_sources)
    assert cli.main(["live", "--out", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert "--live" in captured.err
    assert not list(tmp_path.iterdir())


def test_cli_live_prints_the_estimate_and_stops_without_confirmation(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "live_sources", no_live_sources)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    code = cli.main(["live", "--live", "--scenarios", "noise", "--out", str(tmp_path)])
    assert code == 1
    out = capsys.readouterr().out
    assert "at least" in out and "model calls" in out and "USD" in out and "aborted" in out
    assert "with 1.5x turns" in out
    assert not list(tmp_path.iterdir())


def test_cli_live_with_yes_runs_on_the_live_sources_without_langsmith_keys(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setattr(cli, "live_sources", lambda region: (OfflineModels(), OfflineJudge()))
    monkeypatch.setattr(cli, "langsmith_port", no_live_sources)
    code = cli.main(
        [
            "live",
            "--live",
            "--yes",
            "--scenarios",
            "noise",
            "--variants",
            "single",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert loads((tmp_path / "live.json").read_text())["aggregates"][0]["runs"] == 1


def test_cli_live_reports_to_langsmith_when_its_key_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake")
    monkeypatch.setattr(cli, "live_sources", lambda region: (OfflineModels(), OfflineJudge()))
    calls = []

    class Port:
        def upload_datasets(self):
            calls.append("upload")

        def evaluate(self, variant, target, *, judge, scenarios):
            calls.append(variant.name)
            for example in incident_examples():
                if example["inputs"]["scenario"] in scenarios:
                    target(example["inputs"])

    monkeypatch.setattr(cli, "langsmith_port", lambda: Port())
    code = cli.main(
        [
            "live",
            "--live",
            "--yes",
            "--scenarios",
            "noise",
            "--variants",
            "single",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0 and calls == ["upload", "single/react/langgraph"]
    assert loads((tmp_path / "live.json").read_text())["aggregates"][0]["runs"] == 1


def live_args(tmp_path, *variants):
    return [
        "live",
        "--live",
        "--yes",
        "--scenarios",
        "noise",
        "--variants",
        *(variants or ("single",)),
        "--out",
        str(tmp_path),
    ]


class FailingPort:
    """A LangSmith port double whose upload or chosen variants fail, after replaying targets."""

    def __init__(self, out, *, upload_fails=False, failing=()):
        self.out = out
        self.upload_fails = upload_fails
        self.failing = set(failing)
        self.published_first = None
        self.outputs = []

    def upload_datasets(self):
        self.published_first = (self.out / "live.json").exists()
        if self.upload_fails:
            raise ConnectionError("langsmith unreachable")

    def evaluate(self, variant, target, *, judge, scenarios):
        for scenario in scenarios:
            self.outputs.append(target({"scenario": scenario}))
        if variant.name in self.failing:
            raise RuntimeError(f"experiment {variant.name} rejected")


def test_cli_live_keeps_the_local_results_when_langsmith_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake")
    monkeypatch.setattr(cli, "live_sources", lambda region: (OfflineModels(), OfflineJudge()))
    port = FailingPort(tmp_path, upload_fails=True)
    monkeypatch.setattr(cli, "langsmith_port", lambda: port)
    assert cli.main(live_args(tmp_path)) == 0
    assert port.published_first is True
    assert loads((tmp_path / "live.json").read_text())["aggregates"][0]["runs"] == 1
    status = loads((tmp_path / "live-langsmith.json").read_text())
    assert status == {"datasets": "failed: ConnectionError: langsmith unreachable"}


def test_cli_live_records_each_variants_langsmith_outcome(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake")
    monkeypatch.setattr(cli, "live_sources", lambda region: (OfflineModels(), OfflineJudge()))
    port = FailingPort(tmp_path, failing={"single/react/langgraph"})
    monkeypatch.setattr(cli, "langsmith_port", lambda: port)
    assert cli.main(live_args(tmp_path, "single", "flat")) == 0
    status = loads((tmp_path / "live-langsmith.json").read_text())
    assert status == {
        "datasets": "ok",
        "single/react/langgraph": (
            "failed: RuntimeError: experiment single/react/langgraph rejected"
        ),
        "flat/react/langgraph": "ok",
    }
    assert "rejected" in capsys.readouterr().out


def test_cli_live_experiments_replay_the_local_runs_without_running_again(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake")
    monkeypatch.setattr(cli, "live_sources", lambda region: (OfflineModels(), OfflineJudge()))
    port = FailingPort(tmp_path)
    original = port.upload_datasets

    def upload():
        original()
        monkeypatch.setattr(runner, "run_scenario", no_live_sources)

    port.upload_datasets = upload
    monkeypatch.setattr(cli, "langsmith_port", lambda: port)
    assert cli.main(live_args(tmp_path)) == 0
    local = loads((tmp_path / "live.json").read_text())["outcomes"][0]
    assert port.outputs[0]["scores"] == local["scores"]
    assert port.outputs[0]["eval_error"] is None


def test_target_passes_on_an_evaluation_error_and_langsmith_does_not_judge_again():
    record = run_scenario(SCENARIOS["noise"], FLAT, models=OfflineModels())
    outcome = Outcome(scenario="noise", variant=FLAT.name, eval_error="ValueError: judge down")
    target = cli.replay_target({"noise": (record, outcome)})
    outputs = target({"scenario": "noise"})
    assert outputs["eval_error"] == "ValueError: judge down" and outputs["scores"] == []
    evaluators = {}

    class Refusing(OfflineJudge):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("the judge must not run again")

    LangSmithPort(
        FakeClient(),
        evaluate=lambda t, **kwargs: evaluators.update(
            {e.__name__: e for e in kwargs["evaluators"]}
        ),
    ).evaluate(FLAT, target, judge=Refusing())
    run = SimpleNamespace(outputs=outputs)
    example = SimpleNamespace(outputs=SCENARIOS["noise"].truth.model_dump(mode="json"))
    assert all(e(run, example) == {"results": []} for e in evaluators.values())


def test_a_replayed_crash_raises_so_langsmith_records_the_error():
    outcome = Outcome(scenario="noise", variant=FLAT.name, error="RuntimeError: model down")
    with pytest.raises(RuntimeError, match="model down"):
        cli.replay_target({"noise": (None, outcome)})({"scenario": "noise"})


def test_progress_shows_an_evaluation_error(capsys):
    cli._shown(Outcome(scenario="noise", variant="single", eval_error="ValueError: judge down"))
    assert "eval error: ValueError: judge down" in capsys.readouterr().out


def test_makefile_guards_the_live_evaluation():
    makefile = (REPO_ROOT / "Makefile").read_text()
    assert "eval-offline:" in makefile
    live = makefile.split("eval-live:")[1].split("\n\n")[0]
    assert "require-confirm" in live and "--live" in live and "--yes" not in live
    assert "docs/report/results" in makefile
