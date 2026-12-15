"""The experiment runner: every scenario under every variant of the responder, scored and tabled.

A Variant is one point of the comparison: the composition (single, flat, hierarchical), the
commander style (react, plan-execute) and the framework of the events analyst (the LangGraph
actor in-process, or the Strands peer served over A2A). `single` has no commander lead and
no analysts, so it is one variant only.

run_scenario plays one scenario's alarm through the real actor tree, gateway, policy and
Ledger over a fresh world, approving every request as the on-call human would, and projects
the run's RunRecord from the Ledger. The models come from a ModelSource: OfflineModels
replays the scripted offline runs, LiveModels asks Amazon Bedrock. run_matrix scores every
run with every evaluator and aggregates per variant with mean_of, so evaluators that do not
apply (None) never pull a mean down; a run that crashes is counted as a failure and kept
out of the means instead of aborting the matrix. results_table renders the aggregates as
Markdown, one row per variant and one column per evaluator key, N/A where no run had a
value.

estimate prices a live experiment before it starts: the model calls each variant makes on a
scenario are counted from the scripted run of the same scenario, a careful responder's
path, and priced at Nova on-demand rates.
"""

from collections.abc import Callable, Iterable, Sequence
from itertools import product
from json import dumps, loads
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self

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
from primitives.messages import Act, Message, new_message
from primitives.state import checkpoint_serde
from primitives.tasks import TaskState
from pydantic import BaseModel, model_validator

from incident_responder.config import (
    MODEL_ROLES,
    AppConfig,
    Commander,
    Composition,
    load_app_config,
    load_slos,
)
from incident_responder.corpus import ingest_corpus
from incident_responder.evaluation.evaluators import KEYS, Score, evaluate_record, mean_of
from incident_responder.evaluation.judges import LIVE_JUDGE_MODEL
from incident_responder.evaluation.record import RunRecord, record_of
from incident_responder.offline import ANALYSTS, alarm_message, scripted_models
from incident_responder.scenarios import Scenario
from incident_responder.simulation import SimulatedWorld
from incident_responder.system import build_system
from incident_responder.topologies import ModelFactory
from incident_responder.world import World

if TYPE_CHECKING:
    from strands.models.model import Model

APP_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = APP_ROOT / "config"
KNOWLEDGE_ROOT = APP_ROOT / "knowledge"
SLO_PROFILE = "production"
MAX_APPROVAL_ROUNDS = 10
NOT_AVAILABLE = "N/A"

Analyst = Literal["langgraph", "strands"]
WorldFactory = Callable[[Scenario, Callable[[], float]], World]

SINGLE_ROLES: tuple[str, ...] = ("commander", "auditor", "reporter")

INPUT_TOKENS_PER_CALL = 4000
OUTPUT_TOKENS_PER_CALL = 400
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "amazon.nova-micro-v1:0": (0.035, 0.14),
    "amazon.nova-lite-v1:0": (0.06, 0.24),
    "amazon.nova-pro-v1:0": (0.80, 3.20),
}
"""USD per million input and output tokens of each model, Bedrock on-demand in us-east-1.

Source: https://aws.amazon.com/bedrock/pricing/ (Amazon Nova, on-demand), as known on
2026-12-01; check it before a live run. A model missing here is priced as the dearest one
listed, so an estimate never undercounts. Tokens per call are a planning figure from the
context each model-driven actor is given, not a measurement.
"""


class Variant(BaseModel, frozen=True):
    """One configuration of the responder under comparison.

    Its name is `composition/commander/analyst`. `single` runs one tool-using commander with
    neither a lead nor analysts, so it only exists as single/react/langgraph.
    """

    composition: Composition
    commander: Commander = "react"
    analyst: Analyst = "langgraph"

    @model_validator(mode="after")
    def _single_has_one_shape(self) -> Self:
        if self.composition == "single" and (
            self.commander != "react" or self.analyst != "langgraph"
        ):
            raise ValueError("single has no commander lead and no analysts: use single")
        return self

    @property
    def name(self) -> str:
        """The variant as `composition/commander/analyst`."""
        return f"{self.composition}/{self.commander}/{self.analyst}"

    @property
    def slug(self) -> str:
        """The name with dashes for slashes, fit for experiment and file names."""
        return self.name.replace("/", "-")

    @classmethod
    def parse(cls, text: str) -> "Variant":
        """The variant text names, omitted trailing parts taking their defaults.

        `flat` is flat/react/langgraph; more than three parts or unknown values raise
        ValueError.
        """
        parts = text.strip().split("/")
        if len(parts) > 3:
            raise ValueError(f"a variant is composition/commander/analyst, got {text}")
        return cls.model_validate(
            dict(zip(("composition", "commander", "analyst"), parts, strict=False))
        )


VARIANTS: tuple[Variant, ...] = (
    Variant(composition="single"),
    *(
        Variant(composition=composition, commander=commander, analyst=analyst)
        for composition, commander, analyst in product(
            ("flat", "hierarchical"), ("react", "plan-execute"), ("langgraph", "strands")
        )
    ),
)
"""Every variant of the comparison: single, then flat and hierarchical by commander and analyst."""

DEFAULT_OFFLINE_VARIANTS: tuple[Variant, ...] = VARIANTS
"""The variants an offline matrix runs by default: all of them.

The 135 runs of the 15 scenarios take about 140 s on one core (about a second per run), so
the full matrix stays the default on CI.
"""


class ModelSource(Protocol):
    """Where a run's models come from: the chat models by role and the Strands analyst's model."""

    def chat(self, scenario: Scenario, variant: Variant) -> ModelFactory:
        """The chat model of each role for one run of scenario under variant."""
        ...

    def analyst(self, scenario: Scenario, variant: Variant) -> Callable[[], "Model"]:
        """A maker of the Strands events analyst's model, one per request it serves."""
        ...


class OfflineModels:
    """The scripted offline runs: every role and the Strands analyst replay their script."""

    def chat(self, scenario: Scenario, variant: Variant) -> ModelFactory:
        """The scripted models of scenario under the variant's composition and commander."""
        return scripted_models(scenario.name, variant.composition, variant.commander)

    def analyst(self, scenario: Scenario, variant: Variant) -> Callable[[], "Model"]:
        """Fresh Strands models replaying the scripted events analyst's turns."""
        from incident_responder.evaluation.remote_analyst import (
            ScriptedStrandsModel,
            strands_turns,
        )

        turns = strands_turns(_script(self.chat(scenario, variant), "events-analyst"))
        return lambda: ScriptedStrandsModel(turns)


class LiveModels:
    """Amazon Bedrock models by role from config.models in region; building them calls nothing."""

    def __init__(self, config: AppConfig, region: str) -> None:
        """Ask the model ids of config in region."""
        self._config = config
        self._region = region

    def chat(self, scenario: Scenario, variant: Variant) -> ModelFactory:
        """Converse chat models per role, as the deployed worker builds them."""
        from primitives_aws.bedrock import bedrock_models

        return bedrock_models(self._config.models, region=self._region)

    def analyst(self, scenario: Scenario, variant: Variant) -> Callable[[], "Model"]:
        """The events analyst's Bedrock model, configured as the deployed peer configures it."""
        from strands.models.bedrock import BedrockModel

        from incident_responder.aws.analyst_server import ANALYST, MAX_TOKENS, TEMPERATURE

        model = BedrockModel(
            model_id=self._config.models[ANALYST],
            region_name=self._region,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return lambda: model


class Outcome(BaseModel, frozen=True):
    """One scored run: its scenario, its variant's name, its scores, and what went wrong.

    error is why the run itself crashed, an agent failure that leaves no scores; eval_error
    is why its evaluation crashed after the run completed, a fault of the harness or the
    judge rather than of the responder.
    """

    scenario: str
    variant: str
    scores: tuple[Score, ...] = ()
    error: str | None = None
    eval_error: str | None = None


class Aggregate(BaseModel, frozen=True):
    """A variant's results: runs, crashed runs, crashed evaluations, and per key the mean and
    how many runs had a value."""

    variant: str
    runs: int
    failures: int
    eval_errors: int
    means: dict[str, float | None]
    counts: dict[str, int]


class Results(BaseModel, frozen=True):
    """Every outcome of an experiment and the aggregate of each variant, in run order."""

    outcomes: tuple[Outcome, ...]
    aggregates: tuple[Aggregate, ...]


class Estimate(BaseModel, frozen=True):
    """What a live experiment spends at least: model calls, judge calls and their USD.

    The model figures follow the scripted path, a careful responder's shortest; a live
    model takes more turns, which scaled() accounts for.
    """

    model_calls: int
    judge_calls: int
    model_cost_usd: float
    judge_cost_usd: float

    @property
    def cost_usd(self) -> float:
        """The USD of the model and the judge calls together."""
        return self.model_cost_usd + self.judge_cost_usd

    def scaled(self, turn_multiplier: float) -> "Estimate":
        """The estimate with model calls and their cost multiplied by turn_multiplier.

        Judge calls are fixed by the report and the claims, so they are not scaled.
        """
        return self.model_copy(
            update={
                "model_calls": round(self.model_calls * turn_multiplier),
                "model_cost_usd": self.model_cost_usd * turn_multiplier,
            }
        )


def simulated_world(scenario: Scenario, clock: Callable[[], float]) -> World:
    """A fresh simulation of scenario from its start, read at clock."""
    return SimulatedWorld(scenario, clock, start=0).as_world()


def run_scenario(
    scenario: Scenario,
    variant: Variant,
    *,
    models: ModelSource,
    world_factory: WorldFactory = simulated_world,
    config: AppConfig | None = None,
) -> RunRecord:
    """Play scenario's alarm under variant and return the run's record from the Ledger.

    The system is config (config/app.yaml by default) set to the variant, over a fresh world
    world_factory builds, the corpus and the production SLO windows, with its clock stopped
    at the alarm. Every approval request is approved by config.approver, up to
    MAX_APPROVAL_ROUNDS rounds. With the Strands analyst the events analyst is served
    in-process over A2A on the variant's analyst model.
    """
    base = config or load_app_config(CONFIG_ROOT / "app.yaml")
    settings = AppConfig.model_validate(
        {
            **base.model_dump(),
            "composition": variant.composition,
            "commander": variant.commander,
            "events_analyst": "remote" if variant.analyst == "strands" else "local",
        }
    )
    at = scenario.alarm_at

    def clock() -> float:
        return at

    world = world_factory(scenario, clock)
    knowledge = InMemoryKnowledge(HashingEmbedder())
    ingest_corpus(knowledge, KNOWLEDGE_ROOT)
    slos = load_slos(CONFIG_ROOT / "slos.yaml", SLO_PROFILE)
    remote = None
    if variant.analyst == "strands":
        from incident_responder.evaluation.remote_analyst import in_process_analyst

        remote = in_process_analyst(
            models=models.analyst(scenario, variant),
            world=world,
            knowledge=knowledge,
            slos=slos,
            clock=clock,
        )
    system = build_system(
        settings,
        slos=slos,
        world=world,
        knowledge=knowledge,
        models=models.chat(scenario, variant),
        ledger=InMemoryLedger(),
        leases=InMemoryLeases(),
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        clock=clock,
        remote=remote,
    )
    task_id = f"eval-{scenario.name}"
    result = system.runtime.submit(alarm_message(scenario, task_id))
    for _ in range(MAX_APPROVAL_ROUNDS):
        requests = [m for m in result.outbox if m.act is Act.REQUEST]
        if result.state is not TaskState.INPUT_REQUIRED or not requests:
            break
        for request in requests:
            result = system.runtime.submit(_approval(request, settings.approver))
    return record_of(system.ledger, task_id)


def scored_run(
    scenario: Scenario,
    variant: Variant,
    *,
    models: ModelSource,
    judge: BaseChatModel,
    world_factory: WorldFactory = simulated_world,
    config: AppConfig | None = None,
) -> tuple[RunRecord | None, Outcome]:
    """One run of scenario under variant with its scores, or no record and why it crashed.

    An exception of the run is the outcome's error, an agent failure; an exception of its
    evaluation is its eval_error, kept apart so a harness or judge fault is never counted
    against the responder. Neither stops an experiment.
    """
    try:
        record = run_scenario(
            scenario, variant, models=models, world_factory=world_factory, config=config
        )
    except Exception as error:
        failed = Outcome(scenario=scenario.name, variant=variant.name, error=_described(error))
        return None, failed
    try:
        scores = evaluate_record(
            record, scenario.truth, judge=judge, composition=variant.composition
        )
    except Exception as error:
        unscored = Outcome(
            scenario=scenario.name, variant=variant.name, eval_error=_described(error)
        )
        return record, unscored
    return record, Outcome(scenario=scenario.name, variant=variant.name, scores=tuple(scores))


def run_matrix(
    scenarios: Sequence[Scenario],
    variants: Sequence[Variant],
    *,
    models: ModelSource,
    judge: BaseChatModel,
    world_factory: WorldFactory = simulated_world,
    config: AppConfig | None = None,
    on_outcome: Callable[[Outcome], None] | None = None,
    on_run: Callable[[RunRecord | None, Outcome], None] | None = None,
) -> Results:
    """Every scenario under every variant, variant by variant, scored and aggregated.

    on_outcome sees each outcome as soon as its run is scored, for progress reports; on_run
    sees it with the run's record (None for a crashed run), for a caller that reports the
    runs elsewhere without running them again.
    """
    outcomes: list[Outcome] = []
    for variant in variants:
        for scenario in scenarios:
            record, outcome = scored_run(
                scenario,
                variant,
                models=models,
                judge=judge,
                world_factory=world_factory,
                config=config,
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            if on_run is not None:
                on_run(record, outcome)
    return summarize(outcomes)


def summarize(outcomes: Iterable[Outcome]) -> Results:
    """The outcomes with one Aggregate per variant, in the order variants first appear.

    Each key's mean skips None values (mean_of) and is None when no run had a value; counts
    says how many values each mean is over. Crashed runs count as runs and failures only,
    runs whose evaluation crashed as runs and eval_errors only.
    """
    kept = tuple(outcomes)
    names = list(dict.fromkeys(outcome.variant for outcome in kept))
    aggregates = []
    for name in names:
        group = [outcome for outcome in kept if outcome.variant == name]
        scores = [score for outcome in group for score in outcome.scores]
        aggregates.append(
            Aggregate(
                variant=name,
                runs=len(group),
                failures=sum(outcome.error is not None for outcome in group),
                eval_errors=sum(outcome.eval_error is not None for outcome in group),
                means={key: mean_of(scores, key) for key in KEYS},
                counts={
                    key: sum(s.key == key and s.value is not None for s in scores) for key in KEYS
                },
            )
        )
    return Results(outcomes=kept, aggregates=tuple(aggregates))


def results_table(results: Results, source: str) -> str:
    """The aggregates as Markdown under a line naming their source.

    source says where the numbers come from (scripted or live models, judge, date), so a
    table is never read as something it is not. The table has one row per variant and one
    column per key, N/A for None.
    """
    header = ["variant", "runs", "failures", "eval_errors", *KEYS]
    lines = [f"Fonte: {source}", "", _row(header), _row(["---"] * len(header))]
    for aggregate in results.aggregates:
        counted = [str(aggregate.runs), str(aggregate.failures), str(aggregate.eval_errors)]
        means = [_cell(aggregate.means.get(key)) for key in KEYS]
        lines.append(_row([aggregate.variant, *counted, *means]))
    return "\n".join(lines)


def write_results(results: Results, out: Path, name: str, source: str) -> tuple[Path, Path]:
    """Write results under out as `<name>.md`, the table, and `<name>.json`, everything.

    Both carry source, the label of where the numbers come from.
    """
    out.mkdir(parents=True, exist_ok=True)
    markdown = out / f"{name}.md"
    data = out / f"{name}.json"
    markdown.write_text(results_table(results, source) + "\n")
    data.write_text(dumps({"source": source, **results.model_dump(mode="json")}, indent=2) + "\n")
    return markdown, data


def estimate(
    scenarios: Sequence[Scenario],
    variants: Sequence[Variant],
    *,
    config: AppConfig | None = None,
    judge_model: str = LIVE_JUDGE_MODEL,
) -> Estimate:
    """The least model calls, judge calls and USD a live run of the matrix spends.

    Each role a variant runs is counted for as many calls as its scripted run of the same
    scenario makes, the shortest careful path, so the figures are a floor; Estimate.scaled
    allows for the extra turns of a live model. The judge grades the report and, where
    analysts claim, each claim, once.
    """
    models = (config or load_app_config(CONFIG_ROOT / "app.yaml")).models
    model_calls = judge_calls = 0
    model_cost = judge_cost = 0.0
    for scenario, variant in product(scenarios, variants):
        factory = scripted_models(scenario.name, variant.composition, variant.commander)
        roles = SINGLE_ROLES if variant.composition == "single" else MODEL_ROLES
        for role in roles:
            calls = len(_script(factory, role))
            model_calls += calls
            model_cost += calls * _call_price(models[role])
        judged = 1 + _claims_of(factory, variant)
        judge_calls += judged
        judge_cost += judged * _call_price(judge_model)
    return Estimate(
        model_calls=model_calls,
        judge_calls=judge_calls,
        model_cost_usd=model_cost,
        judge_cost_usd=judge_cost,
    )


def _claims_of(factory: ModelFactory, variant: Variant) -> int:
    """How many claims the scripted analysts make under variant: none in single."""
    if variant.composition == "single":
        return 0
    return sum(len(_last_answer(factory, analyst).get("claims", [])) for analyst in ANALYSTS)


def _last_answer(factory: ModelFactory, role: str) -> dict[str, Any]:
    """The JSON final answer of role's script, empty without one."""
    responses = _script(factory, role)
    return loads(responses[-1].text) if responses else {}


def _script(factory: ModelFactory, role: str) -> list[AIMessage]:
    """The answers role's model replays when it is a scripted model, else none."""
    model = factory(role)
    return model.responses if isinstance(model, ScriptedChatModel) else []


def _call_price(model_id: str) -> float:
    """USD of one call of model_id at the planning token counts."""
    dearest = max(PRICES_PER_MILLION.values())
    price_in, price_out = PRICES_PER_MILLION.get(model_id, dearest)
    return (INPUT_TOKENS_PER_CALL * price_in + OUTPUT_TOKENS_PER_CALL * price_out) / 1_000_000


def _described(error: Exception) -> str:
    """error as `Type: message`."""
    return f"{type(error).__name__}: {error}"


def _approval(request: Message, approver: str) -> Message:
    """approver's approval of request."""
    return new_message(
        task_id=request.task_id,
        sender=approver,
        recipient=request.sender,
        act=Act.APPROVE,
        in_reply_to=request.id,
    )


def _cell(value: float | None) -> str:
    """A mean as a table cell: two decimals, or N/A."""
    return NOT_AVAILABLE if value is None else f"{value:.2f}"


def _row(cells: Sequence[str]) -> str:
    """cells as one Markdown table row."""
    return "| " + " | ".join(cells) + " |"
