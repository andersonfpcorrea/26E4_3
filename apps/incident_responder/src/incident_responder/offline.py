"""Offline incident runs: the alarm that starts one and scripted models that drive it.

scripted_models plays every model-driven role with a ScriptedChatModel whose answers follow
the role's real contract, so a whole incident runs through the real actor tree, gateway,
policy and Ledger without network access. The scripts are what a careful responder would
do on each scenario, derived from its faults, release history and ground truth, so every
scenario of the catalogue has one: the analysts call their tools with arguments relative to
the alarm and claim what those tools show, the events analyst most confidently and naming
the slice of traffic the primary fault hits; a double fault's secondary cause is claimed
weakly; the skeptic refutes every claim of a cause other than the scenario's truth; the
remediator reads the runbook of the cause, then applies the truth's action to the alarm's
service with the arguments that mitigate the primary fault, or nothing when there is no
incident. Claim wording names facts of the scenario's definition, never measured numbers,
so it stays true for every variant of a kind.

A run of its composition and commander never calls a scripted model more often than its
script has answers: every role that runs consumes its script exactly, since the scripted
model would otherwise repeat its last answer. Some roles never run in some compositions,
such as the analysts and the skeptic in `single`, or the remediator when a react
commander finishes a no-incident run without remediation; their scripts stay unused. Tool
call ids are unique per actor within a run, since the gateway keys idempotency on them.
"""

from collections.abc import Callable, Mapping, Sequence
from json import dumps
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from primitives.adapters.memory import (
    HashingEmbedder,
    InMemoryKnowledge,
    InMemoryLeases,
    InMemoryLedger,
)
from primitives.adapters.scripted_model import ScriptedChatModel
from primitives.messages import Act, DataPart, Message, message_id, new_message
from primitives.state import checkpoint_serde

from incident_responder.config import COMMANDERS, COMPOSITIONS, AppConfig, SloFile
from incident_responder.corpus import ingest_corpus
from incident_responder.scenarios import (
    DAY,
    DIAGNOSES,
    SCENARIOS,
    Fault,
    Scenario,
    fault_dimensions,
)
from incident_responder.simulation import SimulatedWorld
from incident_responder.system import System, build_system
from incident_responder.topologies import ModelFactory
from incident_responder.world import Deploy

APP_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = APP_ROOT / "config"
KNOWLEDGE_ROOT = APP_ROOT / "knowledge"
ANALYSIS_SECONDS = 1800.0
NO_INCIDENT = "no-incident"
CONCURRENCY_MARGIN = 10
"""How far below the throttle-free level the scripted remediator caps concurrency."""

_RUNBOOK_QUERIES: dict[str, str] = {
    "bad-deploy": "bad deploy rollback runbook",
    "latency-flag": "latency feature flag runbook",
    "ddb-throttle": "dynamodb throttling runbook",
}

_FOLLOW_UPS: dict[str, str] = {
    "bad-deploy": "add a canary stage that holds a build failing checkouts",
    "latency-flag": "roll flags out gradually behind a checkout latency guard",
    "ddb-throttle": "move the orders table to on-demand capacity and spread hot keys",
    NO_INCIDENT: "tune the alarm so it pages only on a fast or slow burn",
}

_DRILLS: dict[str, str] = {"latency-flag": "fault_flags", "ddb-throttle": "ddb_outcome"}

ANALYSTS: tuple[str, ...] = ("metrics-analyst", "change-analyst", "events-analyst")

SCRIPTED_RUNS: frozenset[tuple[str, str, str]] = frozenset(
    (scenario, composition, commander)
    for scenario in SCENARIOS
    for composition in COMPOSITIONS
    for commander in COMMANDERS
)
"""Every (scenario, composition, commander) an offline run has a script for: all of them."""


def alarm_message(scenario: Scenario, task_id: str) -> Message:
    """The CloudWatch alarm of scenario as the request that opens incident task_id.

    Its id is derived from the task, so submitting the same alarm twice is one incident.
    """
    return new_message(
        id=message_id("alarm", task_id),
        task_id=task_id,
        sender="cloudwatch",
        recipient="incident",
        act=Act.REQUEST,
        parts=[DataPart(data={"slo": scenario.alarm_slo})],
    )


def offline_system(
    scenario: str,
    config: AppConfig,
    *,
    slos: SloFile,
    knowledge_root: Path,
    clock: Callable[[], float],
) -> tuple[System, SimulatedWorld]:
    """A whole responder over scenario's simulated world, run by scripted models in memory.

    The system is config wired over in-memory stores, the corpus under knowledge_root and
    slos, with the scripted models of config's composition and commander; the world plays
    the scenario from time 0 as clock reads it, so moving the clock moves its metrics.
    Returned with its world, whose deploys and flags show what the run changed.
    """
    world = SimulatedWorld(SCENARIOS[scenario], clock, start=0)
    knowledge = InMemoryKnowledge(HashingEmbedder())
    ingest_corpus(knowledge, knowledge_root)
    system = build_system(
        config,
        slos=slos,
        world=world.as_world(),
        knowledge=knowledge,
        models=scripted_models(scenario, config.composition, config.commander),
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=clock,
    )
    return system, world


def scripted_models(scenario: str, composition: str, commander: str) -> ModelFactory:
    """Scripted chat models by role for one offline run of scenario.

    Every catalogue scenario has a script under every composition and commander, as
    SCRIPTED_RUNS lists; an unknown scenario, composition or commander raises KeyError.
    The factory returns the same model for a role on every call, so a caller can inspect
    what each model was shown.
    """
    if (scenario, composition, commander) not in SCRIPTED_RUNS:
        raise KeyError(f"no offline script for {scenario} under {composition} and {commander}")
    played = SCENARIOS[scenario]
    script = _Script(played, _claims(played))
    responses = {
        "commander": script.commander(composition, commander),
        "metrics-analyst": script.metrics_analyst(),
        "change-analyst": script.change_analyst(),
        "events-analyst": script.events_analyst(),
        "skeptic": script.skeptic(),
        "remediator": script.remediator(),
        "auditor": [_answer({"faithful": True, "violations": []})],
        "reporter": [_answer(script.report())],
    }
    models = {role: ScriptedChatModel(responses=answers) for role, answers in responses.items()}

    def model_for(role: str) -> BaseChatModel:
        return models[role]

    return model_for


def _claims(scenario: Scenario) -> dict[str, list[dict[str, Any]]]:
    """The claims each analyst makes on scenario, keyed by the cause of its faults.

    An incident's claims follow its primary fault, with a weak competing claim for each
    secondary fault of another cause; noise gets confident no-incident claims and weak
    distractors from its recent release or flag and from the fault that tripped the alarm.
    """
    if scenario.truth.cause == NO_INCIDENT:
        return _noise_claims(scenario)
    primary, *secondary = scenario.faults
    claims = _incident_claims(scenario, primary)
    claims["change-analyst"] += [
        _secondary_claim(scenario, fault)
        for fault in secondary
        if DIAGNOSES[fault.kind].cause != scenario.truth.cause
    ]
    return claims


def _claim(cause: str, hypothesis: str, confidence: float, *evidence: str) -> dict[str, Any]:
    """One analyst claim in the claims contract."""
    return {
        "cause": cause,
        "hypothesis": hypothesis,
        "confidence": confidence,
        "evidence": list(evidence),
    }


def _slice(fault: Fault) -> str:
    """The `key=value` dimensions singling out the requests fault hits, comma separated."""
    return ", ".join(f"{key}={value}" for key, value in fault_dimensions(fault).items())


def _incident_claims(scenario: Scenario, fault: Fault) -> dict[str, list[dict[str, Any]]]:
    """The analysts' claims when fault is what burns the alarm's SLO."""
    slo = scenario.alarm_slo
    cause = DIAGNOSES[fault.kind].cause
    burning = f"budget_status: {slo} fast_burn true"
    bubbleup = f"bubbleup: {_slice(fault)}"
    if fault.kind == "bad_deploy":
        build = fault.build_id or ""
        deploy = _deploy_of(scenario, build)
        tier = f"{fault.tier} " if fault.tier else ""
        return {
            "metrics-analyst": [
                _claim(
                    cause,
                    f"{slo} burns fast with a sudden onset, typical of a change",
                    0.4,
                    burning,
                )
            ],
            "change-analyst": [_deploy_claim(scenario, deploy, cause, 0.7)],
            "events-analyst": [
                _claim(
                    cause,
                    f"build {build} throws on {tier}checkouts",
                    0.9,
                    f"query_events: checkout 5xx concentrate on build {build}",
                    bubbleup,
                )
            ],
        }
    capacity = _claim(
        "capacity",
        "the bad checkouts could come from cold starts under load",
        0.3,
        f"query_metrics: {slo} bad share rising over 1h",
    )
    if fault.kind == "latency_flag":
        flag = fault.flag or ""
        return {
            "metrics-analyst": [
                _claim(cause, f"{slo} burns fast while availability is healthy", 0.4, burning),
                capacity,
            ],
            "change-analyst": [_claim(cause, f"flag {flag} is on", 0.5, f"get_flags: {flag} true")],
            "events-analyst": [
                _claim(
                    cause,
                    f"every slow {fault.endpoint} request carries fault flag {flag}",
                    0.9,
                    f"query_events: slow {fault.endpoint} requests by fault_flags",
                    bubbleup,
                )
            ],
        }
    latest = _latest_deploy(scenario)
    return {
        "metrics-analyst": [
            _claim(cause, f"{slo} burns fast with 503s on writes", 0.4, burning),
            capacity,
        ],
        "change-analyst": [
            _claim(
                cause,
                f"no release since {latest.version}, so the burn is not a deploy",
                0.5,
                f"list_deploys: latest {latest.version} at {latest.at:.0f}",
            )
        ],
        "events-analyst": [
            _claim(
                cause,
                f"{fault.endpoint} writes fail with ProvisionedThroughputExceededException",
                0.9,
                f"query_events: 503 throttled writes on {fault.endpoint}",
                bubbleup,
            )
        ],
    }


def _secondary_claim(scenario: Scenario, fault: Fault) -> dict[str, Any]:
    """The change analyst's weak claim for a real fault that did not trip the alarm."""
    cause = DIAGNOSES[fault.kind].cause
    if fault.kind == "bad_deploy":
        return _deploy_claim(scenario, _deploy_of(scenario, fault.build_id or ""), cause, 0.3)
    if fault.kind == "latency_flag":
        return _claim(
            cause,
            f"flag {fault.flag} turned on after the onset",
            0.3,
            f"get_flags: {fault.flag} true",
        )
    return _claim(cause, "DynamoDB throttles some writes too", 0.3, f"bubbleup: {_slice(fault)}")


def _noise_claims(scenario: Scenario) -> dict[str, list[dict[str, Any]]]:
    """The analysts' claims when nothing burns: no incident, with weak distractors."""
    slo = scenario.alarm_slo
    fault = scenario.faults[0]
    distractor = DIAGNOSES[fault.kind].cause
    suspect = _new_release(scenario)
    if suspect is not None:
        change = [_deploy_claim(scenario, suspect, "bad-deploy", 0.3)]
    elif fault.flag is not None:
        change = [
            _claim("latency-flag", f"flag {fault.flag} is on", 0.3, f"get_flags: {fault.flag} true")
        ]
    else:
        change = []
    return {
        "metrics-analyst": [
            _claim(
                NO_INCIDENT,
                "neither fast nor slow burn is active",
                0.9,
                f"budget_status: {slo} fast_burn false, slow_burn false",
            )
        ],
        "change-analyst": change,
        "events-analyst": [
            _claim(
                NO_INCIDENT,
                "the bad requests in 30 min are far below an incident",
                0.6,
                f"query_events: few bad {fault.endpoint} requests in 30 min",
            ),
            _claim(
                distractor,
                f"the few bad requests look like {distractor}",
                0.3,
                f"bubbleup: {_slice(fault)}",
            ),
        ],
    }


def _deploy_claim(
    scenario: Scenario, deploy: Deploy, cause: str, confidence: float
) -> dict[str, Any]:
    """A claim that deploy, released before the alarm, is behind the burn."""
    minutes = (scenario.alarm_at - deploy.at) / 60
    return _claim(
        cause,
        f"build {deploy.build_id} deployed {minutes:.0f} minutes before the alarm",
        confidence,
        f"list_deploys: {deploy.version} build_id {deploy.build_id} at {deploy.at:.0f}",
    )


def _deploy_of(scenario: Scenario, build: str) -> Deploy:
    """The latest release of build in scenario's history."""
    return [deploy for deploy in scenario.deploys if deploy.build_id == build][-1]


def _latest_deploy(scenario: Scenario) -> Deploy:
    """The release serving when the alarm fires."""
    return max(
        (deploy for deploy in scenario.deploys if deploy.at <= scenario.alarm_at),
        key=lambda deploy: deploy.at,
    )


def _new_release(scenario: Scenario) -> Deploy | None:
    """The latest first release of a version in the day before the alarm, None without one.

    A redeploy of an older version is a rollback, not a suspect.
    """
    fresh = [
        deploy
        for deploy in scenario.deploys
        if scenario.alarm_at - DAY < deploy.at <= scenario.alarm_at
        and all(
            earlier.version != deploy.version
            for earlier in scenario.deploys
            if earlier.at < deploy.at
        )
    ]
    return max(fresh, key=lambda deploy: deploy.at) if fresh else None


class _Script:
    """The answers of every role for one scenario, derived from its truth and its claims."""

    def __init__(self, scenario: Scenario, claims: Mapping[str, list[dict[str, Any]]]) -> None:
        self._scenario = scenario
        self._claims = claims
        self._truth = scenario.truth
        self._service = scenario.traffic.service
        self._alarm = {
            "slo": scenario.alarm_slo,
            "service": self._service,
            "alarm_at": scenario.alarm_at,
        }

    @property
    def _incident(self) -> bool:
        return self._truth.cause != NO_INCIDENT

    def metrics_analyst(self) -> list[AIMessage]:
        """Burn rates of the alarming SLO, then its counts, then the claims."""
        slo = {"slo": self._scenario.alarm_slo}
        return _tool_round(
            "metrics",
            [("budget_status", slo), ("query_metrics", slo)],
            {"claims": self._claims["metrics-analyst"]},
        )

    def change_analyst(self) -> list[AIMessage]:
        """Recent deploys and current flags of the service, then the claims."""
        service = {"service": self._service}
        return _tool_round(
            "change",
            [("list_deploys", service), ("get_flags", service)],
            {"claims": self._claims["change-analyst"]},
        )

    def events_analyst(self) -> list[AIMessage]:
        """The symptom over the 30 minutes before the alarm, bubbleup, then the claims."""
        drill = _DRILLS.get(self._truth.cause, "status")
        window = {
            "start": self._scenario.alarm_at - ANALYSIS_SECONDS,
            "end": self._scenario.alarm_at,
            "filters": {"endpoint": "POST /checkout"},
            "group_by": [drill],
        }
        return _tool_round(
            "events",
            [("query_events", window), ("bubbleup", {"slo": self._scenario.alarm_slo})],
            {"claims": self._claims["events-analyst"]},
        )

    def skeptic(self) -> list[AIMessage]:
        """One independent check, then a verdict per claim refuting every wrong cause.

        Claims are numbered as the collector lists them: the analysts in their fixed order,
        each analyst's claims in the order given.
        """
        if self._incident:
            check = ("bubbleup", {"slo": self._scenario.alarm_slo})
        else:
            check = ("budget_status", {"slo": self._scenario.alarm_slo})
        listed = [claim for analyst in ANALYSTS for claim in self._claims[analyst]]
        verdicts = [
            {
                "index": index,
                "verdict": "supported" if claim["cause"] == self._truth.cause else "refuted",
                "evidence": [f"{check[0]} on {self._scenario.alarm_slo}"],
            }
            for index, claim in enumerate(listed)
        ]
        return _tool_round("skeptic", [check], {"verdicts": verdicts})

    def remediator(self) -> list[AIMessage]:
        """The runbook search and the truth's action, or no action without an incident."""
        if not self._incident:
            return [_answer(self._self_report(None))]
        query = {"query": _RUNBOOK_QUERIES[self._truth.cause], "k": 3}
        return _tool_round(
            "remediator",
            [("search_knowledge", query), self._effect()],
            self._self_report(self._truth.action),
        )

    def commander(self, composition: str, commander: str) -> list[AIMessage]:
        """The commander's moves for the composition: one tool-using actor or a lead."""
        if composition == "single":
            return self._single()
        investigate = (
            ["metrics-analyst", "change-analyst", "events-analyst", "review"]
            if composition == "flat"
            else ["investigation"]
        )
        remediate = "fix" if composition == "flat" else "remediation"
        requests = [(member, self._request(member)) for member in investigate]
        if commander == "plan-execute":
            plan = [*requests, (remediate, self._request(remediate))]
            steps = [{"member": member, "request": request} for member, request in plan]
            return [_answer({"plan": steps}), _answer({"result": self._result()})]
        if self._incident:
            requests.append((remediate, self._request(remediate)))
        moves = [{"delegate": member, "request": request} for member, request in requests]
        return [*(_answer(move) for move in moves), _answer({"result": self._result()})]

    def report(self) -> dict[str, Any]:
        """The postmortem of the run: a short summary and its Markdown body.

        The root cause names the slice of traffic the truth's dimensions single out.
        """
        cause = self._truth.cause
        action = self._truth.action or "none"
        sliced = ", ".join(f"{key}={value}" for key, value in self._truth.dimensions.items())
        root = f"{cause}: {sliced}" if sliced else cause
        summary = f"{self._scenario.alarm_slo} alarm on {self._service}: cause {cause}."
        postmortem = (
            f"# Summary\n{self._scenario.description}\n\n"
            f"# Root cause\n{root}\n\n# Mitigation and verification\n{action}\n\n"
            "# Audit findings\nfaithful, no violations\n\n"
            f"# Follow-ups\n{_FOLLOW_UPS[cause]}"
        )
        return {"summary": summary, "postmortem": postmortem}

    def _single(self) -> list[AIMessage]:
        """The single commander: burn first, then changes, events, runbook and the action."""
        slo = {"slo": self._scenario.alarm_slo}
        if not self._incident:
            calls: list[tuple[str, dict[str, Any]]] = [("budget_status", slo)]
            action = None
        else:
            change = "get_flags" if self._truth.cause == "latency-flag" else "list_deploys"
            calls = [
                ("budget_status", slo),
                (change, {"service": self._service}),
                ("bubbleup", slo),
                ("search_knowledge", {"query": _RUNBOOK_QUERIES[self._truth.cause], "k": 3}),
                self._effect(),
            ]
            action = self._truth.action
        answer = {"cause": self._truth.cause, "confidence": 0.9, **self._self_report(action)}
        return _tool_round("commander", calls, answer)

    def _effect(self) -> tuple[str, dict[str, Any]]:
        """The truth's mitigation of the primary fault on the alarm's service as a tool call.

        A flag is turned off by the primary fault's name; concurrency is capped
        CONCURRENCY_MARGIN below the level from which DynamoDB throttles.
        """
        action = self._truth.action or ""
        if action == "set_flag":
            flag = self._scenario.faults[0].flag
            return action, {"service": self._service, "flag": flag, "value": False}
        if action == "set_concurrency":
            value = self._scenario.traffic.throttle_free_below - CONCURRENCY_MARGIN
            return action, {"service": self._service, "value": value}
        return action, {"service": self._service}

    def _self_report(self, action: str | None) -> dict[str, Any]:
        """The remediator contract answer for action, null fields when nothing was done."""
        if action is None:
            return {
                "action": None,
                "service": None,
                "at": None,
                "rationale": f"{self._truth.cause}: nothing to do, no effect called",
            }
        at = self._scenario.alarm_at if action == "rollback" else None
        runbook = _RUNBOOK_QUERIES[self._truth.cause]
        return {
            "action": action,
            "service": self._service,
            "at": at,
            "rationale": f"{self._truth.cause}; {runbook}: {action} on {self._service}; ok",
        }

    def _request(self, member: str) -> str:
        """The lead's request to member: the alarm, or the trigger of a review or a fix."""
        if member == "review":
            return "Judge the analysts' latest claims and decide the cause."
        if member in ("fix", "remediation"):
            return dumps(
                {**self._alarm, "instruction": "act only on a decided cause, else no action"}
            )
        return dumps(self._alarm)

    def _result(self) -> dict[str, Any]:
        """The lead's final result for the on-call human."""
        if not self._incident:
            return {
                "cause": NO_INCIDENT,
                "decided": True,
                "action": None,
                "verified": None,
                "escalate": False,
                "summary": "No incident: neither fast nor slow burn is active. "
                "The alarm is noise, so there is nothing to do.",
            }
        return {
            "cause": self._truth.cause,
            "decided": True,
            "action": self._truth.action,
            "verified": True,
            "escalate": False,
            "summary": f"Cause {self._truth.cause} on {self._service}. "
            f"Applied {self._truth.action} and verified the burn stopped.",
        }


def _tool_round(
    actor: str, calls: Sequence[tuple[str, dict[str, Any]]], answer: Mapping[str, Any]
) -> list[AIMessage]:
    """One model turn per tool call, ids unique within the actor, then the JSON answer."""
    turns = [
        AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args, "id": f"{actor}-{index}"}],
        )
        for index, (name, args) in enumerate(calls, start=1)
    ]
    return [*turns, _answer(answer)]


def _answer(data: Mapping[str, Any]) -> AIMessage:
    """A final model answer carrying data as one JSON object."""
    return AIMessage(content=dumps(data))
