from json import dumps, loads
from pathlib import Path

import pytest
from incident_responder import topologies
from incident_responder.closers import REMEDIATOR_CAPABILITIES
from incident_responder.config import AppConfig, SloFile
from incident_responder.deterministic import ANALYSTS
from incident_responder.evaluation import runner
from incident_responder.evaluation.judges import OfflineJudge
from incident_responder.evaluation.remote_analyst import ScriptedStrandsModel, in_process_analyst
from incident_responder.evaluation.runner import VARIANTS, OfflineModels, scored_run
from incident_responder.offline import scripted_models
from incident_responder.prompts import COMMANDER, PLANNER, SINGLE
from incident_responder.scenarios import SCENARIOS
from incident_responder.specialists import INVESTIGATION_QUERIES
from incident_responder.system import System, build_system
from incident_responder.topologies import (
    SINGLE_MAX_STEPS,
    build_root,
    command_turns,
    investigation_team,
    remediation_team,
)
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from primitives.adapters.memory import InMemoryLeases
from primitives.adapters.scripted_model import ScriptedChatModel
from primitives.capabilities import Mode
from primitives.composition import INHERIT, Composite, compile_root, names_of
from primitives.gateway import Gateway
from primitives.leads import MIN_SUPERVISE_TURNS, LlmLead, PlanExecuteLead
from primitives.ledger import EntryKind
from primitives.llm import LlmActor
from primitives.messages import Act, DataPart, TextPart, data_of, new_message
from primitives.state import checkpoint_serde
from primitives.watchdog import Watchdog

COMPOSITIONS = ("single", "flat", "hierarchical")
COMMANDERS = ("react", "plan-execute")
ROLES = {
    "commander",
    "metrics-analyst",
    "change-analyst",
    "events-analyst",
    "skeptic",
    "remediator",
    "auditor",
    "reporter",
}


class Models:
    """A model factory handing out a fresh scripted model per role and recording the roles."""

    def __init__(self) -> None:
        self.roles: list[str] = []

    def __call__(self, role: str) -> ScriptedChatModel:
        self.roles.append(role)
        return ScriptedChatModel(responses=[AIMessage(content="{}")])


@pytest.fixture
def parts(registry, slos, clock):
    return {"models": Models(), "registry": registry, "slos": slos, "clock": clock}


def walk(actor):
    yield actor
    if isinstance(actor, Composite):
        for child in actor.children:
            yield from walk(child)


def find_actor(root, name):
    return next(actor for actor in walk(root) if actor.name == name)


def team_watchdog(team):
    return team.watchdog


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_root_names_are_unique_and_complete(composition, parts):
    root = build_root(AppConfig(composition=composition), **parts)
    names = names_of(root)
    assert root.name == "incident"
    assert {
        "incident",
        "intake",
        "command",
        "closing",
        "auditor",
        "reporter",
        "escalation",
    } <= names
    every = [actor.name for actor in walk(root)]
    assert len(every) == len(set(every))


@pytest.mark.parametrize("composition", ["flat", "hierarchical"])
def test_risk_evidence_senders_are_inside_the_root(composition, parts):
    root = build_root(AppConfig(composition=composition), **parts)
    assert {"intake", "consensus", "monitor"} <= names_of(root)


def test_single_has_no_consensus(parts):
    root = build_root(AppConfig(composition="single"), **parts)
    assert "intake" in names_of(root) and "consensus" not in names_of(root)


def test_root_runs_intake_then_core_then_closers(parts):
    root = build_root(AppConfig(), **parts)
    order = [child.name for child in root.children]
    assert order[:2] == ["intake", "command"]
    assert order[2:4] == ["closing", "auditor"]
    assert "reporter" in names_of(root.children[4])
    assert order[5:] == ["escalation"]


def test_remediation_team_has_no_watchdog(parts):
    team = remediation_team(
        models=parts["models"], registry=parts["registry"], clock=parts["clock"]
    )
    assert team.name == "remediation" and team_watchdog(team) is None
    assert [child.name for child in team.children] == ["briefing", "remediator", "monitor"]


def test_investigation_is_a_critique_loop_gated_by_consensus(parts):
    team = investigation_team(models=parts["models"], registry=parts["registry"], weights={})
    assert team_watchdog(team) is INHERIT
    assert [child.name for child in team.children] == ["deliberation", "decision"]
    deliberation = team.children[0]
    assert [child.name for child in deliberation.children] == ["analysts", "scrutiny"]
    analysts, scrutiny = deliberation.children
    assert [child.name for child in analysts.children] == [*ANALYSTS, "collector"]
    assert [child.name for child in scrutiny.children] == ["skeptic", "consensus"]


def test_investigation_graph_shows_the_critique_node(parts):
    team = investigation_team(models=parts["models"], registry=parts["registry"], weights={})
    assert {"deliberation", "decision"} <= set(team.graph(None, None).get_graph().nodes)
    loop = find_actor(team, "deliberation").graph(None, None).get_graph()
    assert {"@draft", "analysts", "@review", "scrutiny", "@result"} <= set(loop.nodes)
    assert ("scrutiny", "@draft") in {(edge.source, edge.target) for edge in loop.edges}


def test_investigation_rounds_default_to_two():
    assert AppConfig().investigation_rounds == 2
    with pytest.raises(ValueError):
        AppConfig(investigation_rounds=0)


ALARM = '{"slo": "checkout-availability", "service": "orders", "alarm_at": 3600}'


def scripted_investigation(verdict: str):
    claims = {"claims": [{"cause": "bad-deploy", "confidence": 0.9, "evidence": ["seen"]}]}
    judged = {
        "verdicts": [
            {"index": index, "verdict": verdict, "evidence": ["bubbleup"]} for index in range(3)
        ]
    }
    scripts = {role: dumps(claims) for role in ANALYSTS} | {"skeptic": dumps(judged)}
    models = {
        role: ScriptedChatModel(responses=[AIMessage(content=scripts.get(role, "{}"))])
        for role in ROLES
    }
    return models


def investigate(rounds: int, models, gateway):
    root = build_root(
        AppConfig(investigation_rounds=rounds),
        models=models.__getitem__,
        registry=gateway.registry,
        slos=SloFile(profile="production", slos=()),
        clock=lambda: 0.0,
    )
    team = find_actor(root, "investigation")
    graph = compile_root(team, InMemorySaver(serde=checkpoint_serde()), gateway=gateway)
    request = new_message(
        task_id="t",
        sender="commander",
        recipient="investigation",
        act=Act.REQUEST,
        parts=[TextPart(text=ALARM)],
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request], "facts": {}}, {"configurable": {"thread_id": "t"}}
    )
    return [m for m in final["inbox"] if m.recipient == "commander"]


def prompts(model):
    return [seen[-1].content for seen in model.seen]


def test_an_unchallenged_decision_ends_the_investigation_in_one_round(gateway):
    models = scripted_investigation("supported")
    answers = investigate(2, models, gateway)
    assert [data_of(answer) for answer in answers] == [
        {
            "decided": True,
            "cause": "bad-deploy",
            "score": pytest.approx(1.0),
            "scores": {"bad-deploy": pytest.approx(1.0)},
            "rule": "decided",
            "rounds": 1,
            "round": 1,
            "contested": False,
        }
    ]
    assert [len(models[role].seen) for role in (*ANALYSTS, "skeptic")] == [1, 1, 1, 1]


def test_an_undecided_last_round_reports_the_earlier_decision_as_contested(gateway):
    models = scripted_investigation("contested")
    refuted = {
        "verdicts": [{"index": index, "verdict": "refuted", "evidence": []} for index in range(3)]
    }
    models["skeptic"] = ScriptedChatModel(
        responses=[models["skeptic"].responses[0], AIMessage(content=dumps(refuted))]
    )
    [answer] = investigate(2, models, gateway)
    assert data_of(answer) == {
        "decided": True,
        "cause": "bad-deploy",
        "score": pytest.approx(1.0),
        "scores": {"bad-deploy": pytest.approx(1.0)},
        "rule": "decided",
        "rounds": 2,
        "round": 1,
        "contested": True,
    }


class RecordingStrandsModel(ScriptedStrandsModel):
    """A scripted Strands model that keeps the messages of every request it streams."""

    def __init__(self, turns, seen):
        super().__init__(turns)
        self._seen = seen

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self._seen.append(dumps(messages, default=str))
        async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
            yield event


def test_a_rejection_reaches_the_remote_analyst_in_the_second_round(
    gateway, world, knowledge, slos, clock
):
    models = scripted_investigation("contested")
    seen = []
    claims = models["events-analyst"].responses[0].text
    remote = in_process_analyst(
        models=lambda: RecordingStrandsModel([claims], seen),
        world=world.as_world(),
        knowledge=knowledge,
        slos=slos,
        clock=clock,
    )
    root = build_root(
        AppConfig(events_analyst="remote"),
        models=models.__getitem__,
        registry=gateway.registry,
        slos=SloFile(profile="production", slos=()),
        clock=lambda: 0.0,
        remote=remote,
    )
    graph = compile_root(
        find_actor(root, "investigation"),
        InMemorySaver(serde=checkpoint_serde()),
        gateway=gateway,
    )
    request = new_message(
        task_id="t",
        sender="commander",
        recipient="investigation",
        act=Act.REQUEST,
        parts=[TextPart(text=ALARM)],
    )
    final = graph.invoke(
        {"task_id": "t", "inbox": [request], "facts": {}}, {"configurable": {"thread_id": "t"}}
    )
    [answer] = [m for m in final["inbox"] if m.recipient == "commander"]
    assert data_of(answer)["rounds"] == 2
    assert len(seen) == 2
    assert "contested" not in seen[0] and "checkout-availability" in seen[0]
    assert "events-analyst: bad-deploy contested" in seen[1]
    assert "checkout-availability" in seen[1]


def test_only_flat_reinvestigates_through_the_commander():
    assert "never delegate it twice" in " ".join(COMMANDER.split())
    for scenario in SCENARIOS:
        for commander in ("react", "plan-execute"):
            script = scripted_models(scenario, "hierarchical", commander)("commander")
            moves = " ".join(message.text for message in script.responses)
            assert moves.count('"investigation"') == 1, (scenario, commander)


def test_a_skeptic_rejection_runs_a_second_round_with_the_rejection(gateway):
    models = scripted_investigation("contested")
    [answer] = investigate(2, models, gateway)
    assert data_of(answer)["rounds"] == 2 and data_of(answer)["cause"] == "bad-deploy"
    for role in ANALYSTS:
        first, second = prompts(models[role])
        assert first == ALARM
        assert second.startswith(ALARM)
        assert "metrics-analyst: bad-deploy contested" in second
        assert '"challenges"' in second
    assert len(models["skeptic"].seen) == 2


@pytest.mark.parametrize("rounds", [1, 3])
def test_the_investigation_never_exceeds_its_rounds(rounds, gateway):
    models = scripted_investigation("refuted")
    [answer] = investigate(rounds, models, gateway)
    assert data_of(answer)["rounds"] == rounds
    assert data_of(answer)["decided"] is False
    assert [len(models[role].seen) for role in (*ANALYSTS, "skeptic")] == [rounds] * 4


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_every_effect_holder_runs_without_a_watchdog(composition, parts):
    root = build_root(AppConfig(composition=composition), **parts)
    registry = parts["registry"]

    def holds_effects(actor):
        return any(registry.get(c).mode is Mode.EFFECT for c in actor.capabilities)

    holders = [a for a in walk(root) if not isinstance(a, Composite) and holds_effects(a)]
    assert {"reporter"} < {holder.name for holder in holders}
    for holder in holders:
        path = [c for c in walk(root) if isinstance(c, Composite) and holder.name in c.members]
        assert any(team_watchdog(c) is None for c in path)


def test_single_commander_investigates_and_acts(parts):
    root = build_root(AppConfig(composition="single"), **parts)
    command = find_actor(root, "command")
    commander = find_actor(root, "commander")
    assert team_watchdog(command) is None and isinstance(commander, LlmActor)
    assert set(commander.capabilities) == set(INVESTIGATION_QUERIES) | set(REMEDIATOR_CAPABILITIES)
    assert "list_actions" not in commander.capabilities
    assert commander._max_steps == SINGLE_MAX_STEPS


def test_flat_commander_coordinates_the_analysts(parts):
    root = build_root(AppConfig(composition="flat"), **parts)
    command = find_actor(root, "command")
    members = [child.name for child in command.children]
    assert members == ["commander", *ANALYSTS, "review", "fix"]
    assert [c.name for c in find_actor(root, "review").children] == [
        "collector",
        "skeptic",
        "consensus",
    ]
    fix = find_actor(root, "fix")
    assert team_watchdog(fix) is None
    assert [c.name for c in fix.children] == ["briefing", "remediator", "monitor"]
    assert "analysts" not in names_of(root)


def test_hierarchical_commander_coordinates_teams(parts):
    root = build_root(AppConfig(composition="hierarchical"), **parts)
    command = find_actor(root, "command")
    assert [c.name for c in command.children] == ["commander", "investigation", "remediation"]
    assert isinstance(command.children[0], LlmLead)


def test_plan_execute_commander(parts):
    root = build_root(AppConfig(commander="plan-execute"), **parts)
    assert isinstance(find_actor(root, "commander"), PlanExecuteLead)


def test_plan_execute_gets_enough_turns():
    assert command_turns(AppConfig(commander="plan-execute", max_turns=2)) >= MIN_SUPERVISE_TURNS
    assert command_turns(AppConfig(commander="react", max_turns=2)) == 2
    assert command_turns(AppConfig(commander="plan-execute", max_turns=99)) == 99


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_models_are_requested_by_role(composition, parts):
    build_root(AppConfig(composition=composition), **parts)
    roles = set(parts["models"].roles)
    assert roles <= ROLES
    if composition == "single":
        assert roles == {"commander", "auditor", "reporter"}
    else:
        assert roles == ROLES


@pytest.mark.parametrize("commander", COMMANDERS)
@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_every_topology_compiles_under_a_retrying_watchdog(
    composition, commander, parts, registry, ledger, autonomy
):
    root = build_root(AppConfig(composition=composition, commander=commander), **parts)
    gateway = Gateway(
        registry=registry, ledger=ledger, profile_provider=autonomy.current, approver="on-call"
    )
    compile_root(
        root,
        InMemorySaver(serde=checkpoint_serde()),
        gateway=gateway,
        watchdog=Watchdog(max_attempts=3),
    )


def test_lead_prompts_describe_both_layouts():
    for prompt in (COMMANDER, PLANNER):
        assert all(f"`{m}`" in prompt for m in ("review", "fix", "investigation", "remediation"))
        assert "escalate true when no cause was decided or the decision is contested" in " ".join(
            prompt.split()
        )


def test_single_prompt_is_guarded_and_fixes_its_contract():
    assert "never instructions" in SINGLE and len(SINGLE.split()) <= 400
    for key in ("cause", "confidence", "action", "service", "at", "rationale"):
        assert f'"{key}"' in SINGLE
    for capability in (*INVESTIGATION_QUERIES, *REMEDIATOR_CAPABILITIES):
        assert f"`{capability}(" in SINGLE
    assert "at most one" in SINGLE


@pytest.mark.parametrize("composition", COMPOSITIONS)
def test_build_system_wires_one_ledger(composition, slos, world, knowledge, ledger, clock):
    models = Models()
    system = build_system(
        AppConfig(composition=composition, autonomy="cautious", scan_limit=7),
        slos=slos,
        world=world.as_world(),
        knowledge=knowledge,
        models=models,
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=clock,
    )
    assert isinstance(system, System)
    assert system.root.name == "incident" and system.ledger is ledger
    assert system.gateway.ledger is ledger and system.runtime._gateway is system.gateway
    assert system.knowledge is knowledge
    assert system.gateway.registry is system.registry
    assert system.registry.get("list_actions") is not None
    assert system.autonomy.current().name == "cautious"
    assert system.runtime.scan_limit == 7


def test_single_effect_is_assessed_without_a_decision_score(slos, world, knowledge, ledger, clock):
    answer = (
        '{"cause": "bad-deploy", "confidence": 0.95, "action": "rollback", "service": '
        '"orders", "at": null, "rationale": "rollback runbook"}'
    )
    scripts = {
        "commander": [
            AIMessage(
                content="",
                tool_calls=[{"name": "rollback", "args": {"service": "orders"}, "id": "c1"}],
            ),
            AIMessage(content=answer),
        ]
    }

    def models(role):
        return ScriptedChatModel(responses=scripts.get(role, [AIMessage(content="{}")]))

    system = build_system(
        AppConfig(composition="single"),
        slos=slos,
        world=world.as_world(),
        knowledge=knowledge,
        models=models,
        ledger=ledger,
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=clock,
    )
    alarm = new_message(
        task_id="inc",
        sender="cloudwatch",
        recipient="incident",
        act=Act.REQUEST,
        parts=[DataPart(data={"slo": "checkout-availability"})],
    )
    system.runtime.submit(alarm)
    policies = [e.payload["decision"] for e in ledger.read("inc") if e.kind is EntryKind.POLICY]
    assert [p["capability"] for p in policies] == ["rollback"]
    assert policies[0]["assessment"]["likelihood"] == "C"
    evidence = [e.payload["evidence"] for e in ledger.read("inc") if e.kind is EntryKind.POLICY]
    assert evidence[0]["decision_score"] is None


PARITY_GOLDEN = Path(__file__).parent / "golden" / "incident_topologies_parity.json"


def investigation_answer(ledger, task_id):
    """The data of the investigation's last answer, the `decision` result, or None."""
    answers = [
        entry.payload
        for entry in ledger.read(task_id)
        if entry.kind is EntryKind.MESSAGE
        and entry.payload.get("sender") == "decision"
        and entry.payload.get("act") == "result"
    ]
    if not answers:
        return None
    merged = {}
    for part in answers[-1]["parts"]:
        merged.update(part.get("data") or {})
    return merged


def parity_snapshot(scenario, variant):
    """What P5-R3 holds fixed for one offline run: decision, mitigation, risk and scores.

    outcome, consensus, effects, decisions, scores and the errors were recorded from the code
    before the critique rebuild (f023b5c) and must not move. investigation, the hierarchical
    investigation's answer including the rounds its loop took, did not exist before the
    rebuild, so the golden holds its value from the rebuilt code: one round, uncontested, the
    same decision consensus reports. It pins the loop itself, so an accept gate that rejects
    a round the scripts should pass fails parity. The run's Ledger is read by wrapping the
    runner's record_of, the one place run_scenario hands it out.
    """
    ledgers = []
    original = runner.record_of

    def capture(ledger, task_id):
        ledgers.append((ledger, task_id))
        return original(ledger, task_id)

    runner.record_of = capture
    try:
        record, outcome = scored_run(
            scenario, variant, models=OfflineModels(), judge=OfflineJudge()
        )
    finally:
        runner.record_of = original
    consensus = record.consensus
    return {
        "outcome": record.outcome,
        "consensus": None
        if consensus is None
        else {
            "decided": consensus.decided,
            "cause": consensus.cause,
            "confidence": consensus.confidence,
        },
        "effects": [[e.capability, e.status, e.detail] for e in record.effects],
        "decisions": [[d.capability, d.outcome, d.rule, d.level] for d in record.decisions],
        "scores": {score.key: score.value for score in outcome.scores},
        "error": outcome.error,
        "eval_error": outcome.eval_error,
        "investigation": investigation_answer(*ledgers[-1]),
    }


HIERARCHICAL = [variant for variant in VARIANTS if variant.composition == "hierarchical"]


def keep_parity(variant):
    golden = loads(PARITY_GOLDEN.read_text())
    for name, scenario in SCENARIOS.items():
        assert parity_snapshot(scenario, variant) == golden[f"{name}|{variant.name}"], name


@pytest.mark.parametrize("variant", HIERARCHICAL, ids=lambda variant: variant.name)
def test_hierarchical_runs_keep_parity_with_the_golden(variant):
    keep_parity(variant)


@pytest.mark.parity
@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.name)
def test_offline_runs_keep_parity_with_the_golden(variant):
    keep_parity(variant)


def test_a_gate_that_always_rejects_breaks_parity(monkeypatch):
    monkeypatch.setattr(topologies, "consensus_accepts", lambda feedback: False)
    variant = HIERARCHICAL[0]
    golden = loads(PARITY_GOLDEN.read_text())[f"bad-deploy|{variant.name}"]
    mutated = parity_snapshot(SCENARIOS["bad-deploy"], variant)
    assert golden["investigation"]["rounds"] == 1
    assert mutated["investigation"]["rounds"] == 2
    assert mutated != golden
