"""The incident's actor tree in each composition: single, flat and hierarchical.

Every composition shares the same frame: intake turns the alarm into SLO context, a core
named `command` investigates and remediates, closing, the auditor and the reporter close the
incident, and escalation tells the on-call human how it ended. Only the core differs.
`single` is one tool-using commander; `flat` is a commander lead that coordinates the
analysts itself before a review and a fix; and `hierarchical` is a commander lead over an
investigation team and a remediation team. The investigation is a critique loop: the
analysts fan out and their claims are collected, the skeptic judges them and consensus
scores them, and the analysts go again with the skeptic's challenges until consensus decides
a cause no verdict disputes or the rounds run out. In `flat` the commander itself owns that
loop, delegating the analysts again after an undecided review.

In `single` no consensus runs, so the gateway's risk provider finds no decision
score and assesses every effect with likelihood C. That is deliberate: the commander's
self-reported confidence is the governed party's own claim, and the core never accepts an
actor's claim about itself as risk evidence. closing still passes that confidence to the
auditor.

The gateway and the watchdog are not part of the tree: the Runtime injects them once and
every composite inherits them. Each actor holding an effect capability sits in a composite
built with watchdog None, because the core refuses to let a retrying watchdog run effects.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from primitives.actors import Actor
from primitives.capabilities import CapabilityRegistry
from primitives.composition import (
    INHERIT,
    Composite,
    WatchdogSetting,
    critique,
    fanout,
    sequence,
    supervise,
)
from primitives.leads import MIN_SUPERVISE_TURNS, LlmLead, PlanExecuteLead
from primitives.llm import LlmActor

from incident_responder.closers import REMEDIATOR_CAPABILITIES, auditor, remediator, reporter
from incident_responder.config import (
    DEFAULT_INVESTIGATION_ROUNDS,
    DEFAULT_REMOTE_TIMEOUT,
    AppConfig,
    SloFile,
)
from incident_responder.deterministic import (
    briefing,
    closing,
    collector,
    consensus,
    consensus_accepts,
    decision,
    escalation,
    intake,
    monitor,
    reinvestigation,
)
from incident_responder.prompts import COMMANDER, PLANNER, SINGLE
from incident_responder.specialists import INVESTIGATION_QUERIES, analyst, analyst_brief, skeptic

ModelFactory = Callable[[str], BaseChatModel]


class RemoteFactory(Protocol):
    """Builds the actor standing in for a specialist served by a remote peer.

    It receives the specialist's actor name, the query capabilities its local twin holds, the
    registry to check them against and the seconds one request may take;
    primitives_aws.a2a.RemoteActor partially applied to a url and a signer is one.
    """

    def __call__(
        self,
        name: str,
        *,
        capabilities: Sequence[str],
        registry: CapabilityRegistry,
        timeout: float,
    ) -> Actor:
        """The remote actor called name."""
        ...


SINGLE_MAX_STEPS = 16

SINGLE_CAPABILITIES: tuple[str, ...] = tuple(
    dict.fromkeys((*INVESTIGATION_QUERIES, *REMEDIATOR_CAPABILITIES))
)


def _analysts(
    models: ModelFactory,
    registry: CapabilityRegistry,
    remote: RemoteFactory | None = None,
    remote_timeout: float = DEFAULT_REMOTE_TIMEOUT,
) -> list[Actor]:
    """The three analysts in the order the collector credits their claims.

    With remote, the events analyst is the remote actor it builds, holding the same query
    capabilities as the local twin and waiting at most remote_timeout per request; no model
    is then asked for that role.
    """
    analysts: list[Actor] = [
        analyst("metrics", model=models("metrics-analyst"), registry=registry),
        analyst("change", model=models("change-analyst"), registry=registry),
    ]
    if remote is None:
        analysts.append(analyst("events", model=models("events-analyst"), registry=registry))
    else:
        _, capabilities = analyst_brief("events")
        analysts.append(
            remote(
                "events-analyst",
                capabilities=capabilities,
                registry=registry,
                timeout=remote_timeout,
            )
        )
    return analysts


def _judges(
    models: ModelFactory, registry: CapabilityRegistry, weights: Mapping[str, float]
) -> list[Actor]:
    """The skeptic and consensus, which turn the collected claims into a decision."""
    return [
        skeptic(model=models("skeptic"), registry=registry),
        consensus(weights=weights),
    ]


def investigation_team(
    *,
    models: ModelFactory,
    registry: CapabilityRegistry,
    weights: Mapping[str, float],
    rounds: int = DEFAULT_INVESTIGATION_ROUNDS,
    watchdog: WatchdogSetting = INHERIT,
    remote: RemoteFactory | None = None,
    remote_timeout: float = DEFAULT_REMOTE_TIMEOUT,
) -> Composite:
    """The `investigation` team: a critique loop of the analysts and the skeptic, then decision.

    `deliberation` is the loop. Its producer is `analysts`, the analysts fanning out with
    their collector, which credits each result to the analyst at the same position, so the
    order is fixed by construction. Its critic is `scrutiny`: the skeptic judges the
    collected claims and consensus scores them, and consensus_accepts on that score is the
    accept gate. A rejected round sends the analysts the original request with the
    challenged claims (reinvestigation), for at most rounds rounds. The team answers with the
    last round's consensus decision and the rounds taken. It holds no effect, so a retrying
    watchdog may supervise it. With remote, the events analyst is served by a remote peer,
    each request waiting at most remote_timeout.
    """
    analysts = _analysts(models, registry, remote, remote_timeout)
    gathered = fanout(
        "analysts", analysts, join=collector(tuple(member.name for member in analysts))
    )
    scrutiny = sequence("scrutiny", _judges(models, registry, weights))
    deliberation = critique(
        "deliberation",
        gathered,
        scrutiny,
        accept=consensus_accepts,
        max_rounds=rounds,
        revise=reinvestigation,
    )
    return sequence("investigation", [deliberation, decision()], watchdog=watchdog)


def remediation_team(
    *,
    models: ModelFactory,
    registry: CapabilityRegistry,
    clock: Callable[[], float],
    name: str = "remediation",
) -> Composite:
    """The remediation team: briefing, the remediator, then the monitor, never retried.

    briefing writes the remediator's request from the recorded decision, so whatever the
    caller asks only triggers the team; the monitor then verifies the action. The team runs
    without a watchdog, because the remediator holds effects. It answers with the monitor's
    verification.
    """
    return sequence(
        name,
        [
            briefing(),
            remediator(model=models("remediator"), registry=registry),
            monitor(clock=clock),
        ],
        watchdog=None,
    )


def command_turns(config: AppConfig) -> int:
    """The delegation budget of the commander lead: enough for a full plan with a replan."""
    if config.commander == "plan-execute":
        return max(config.max_turns, MIN_SUPERVISE_TURNS)
    return config.max_turns


def _lead(config: AppConfig, models: ModelFactory, members: Sequence[Actor]) -> Actor:
    """The `commander` lead of the configured style over the given members."""
    names = [member.name for member in members]
    if config.commander == "plan-execute":
        return PlanExecuteLead(
            name="commander", instructions=PLANNER, model=models("commander"), members=names
        )
    return LlmLead(
        name="commander", instructions=COMMANDER, model=models("commander"), members=names
    )


def _core(
    config: AppConfig,
    models: ModelFactory,
    registry: CapabilityRegistry,
    clock: Callable[[], float],
    remote: RemoteFactory | None,
) -> Composite:
    """The `command` core of the configured composition."""
    if config.composition == "single":
        commander = LlmActor(
            name="commander",
            instructions=SINGLE,
            model=models("commander"),
            capabilities=SINGLE_CAPABILITIES,
            registry=registry,
            max_steps=SINGLE_MAX_STEPS,
        )
        return sequence("command", [commander], watchdog=None)
    weights = config.consensus_weights
    members: list[Actor]
    if config.composition == "flat":
        analysts = _analysts(models, registry, remote, config.remote_timeout)
        review = sequence(
            "review",
            [
                collector(tuple(member.name for member in analysts)),
                *_judges(models, registry, weights),
            ],
        )
        fix = remediation_team(models=models, registry=registry, clock=clock, name="fix")
        members = [*analysts, review, fix]
    else:
        members = [
            investigation_team(
                models=models,
                registry=registry,
                weights=weights,
                rounds=config.investigation_rounds,
                remote=remote,
                remote_timeout=config.remote_timeout,
            ),
            remediation_team(models=models, registry=registry, clock=clock),
        ]
    return supervise(
        "command", _lead(config, models, members), members, max_turns=command_turns(config)
    )


def build_root(
    config: AppConfig,
    *,
    models: ModelFactory,
    registry: CapabilityRegistry,
    slos: SloFile,
    clock: Callable[[], float],
    remote: RemoteFactory | None = None,
) -> Composite:
    """The `incident` root: intake, the core, closing, the auditor, the reporter, escalation.

    models gives each model-driven actor its chat model by role name: commander,
    metrics-analyst, change-analyst, events-analyst, skeptic, remediator, auditor and
    reporter; `single` asks only for commander, auditor and reporter. When
    config.events_analyst is `remote`, the flat and hierarchical events analyst is the actor
    remote builds and events-analyst is not asked for; without remote that raises ValueError,
    so a remote configuration never silently runs the local twin. The reporter stores
    its postmortem through an effect, so it runs inside `report`, a composite without a
    watchdog. escalation then always informs config.approver of the outcome, so an
    undecided, unverified or blocked incident reaches a human.
    """
    served = _remote(config, remote)
    report = sequence(
        "report", [reporter(model=models("reporter"), registry=registry)], watchdog=None
    )
    return sequence(
        "incident",
        [
            intake(slos=slos, clock=clock),
            _core(config, models, registry, clock, served),
            closing(),
            auditor(model=models("auditor")),
            report,
            escalation(approver=config.approver),
        ],
    )


def _remote(config: AppConfig, remote: RemoteFactory | None) -> RemoteFactory | None:
    """The remote factory the configured core uses: remote when the events analyst is remote."""
    if config.events_analyst == "local" or config.composition == "single":
        return None
    if remote is None:
        raise ValueError("events_analyst is remote but no remote factory was given")
    return remote
