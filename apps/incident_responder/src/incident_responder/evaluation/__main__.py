"""Command line of the experiments: `python -m incident_responder.evaluation offline|live`.

`offline` runs the scenario and variant matrix on the scripted models and the offline judge,
with no network and LangSmith tracing off, and writes offline.md (the table) and
offline.json (every score) under --out, both labelled with their source. `live` runs it on
Amazon Bedrock and costs money: it refuses to start without --live, prints an estimate of
the model calls and their cost first (a floor from the scripted path, and that floor times
--turn-multiplier), and asks for a yes on the terminal unless --yes is given. The matrix
always runs locally first and its results are written to live.md and live.json before
LangSmith is contacted, so a LangSmith failure never loses a paid run. When
LANGSMITH_API_KEY is set, the datasets are then uploaded and each variant becomes a
LangSmith experiment that replays the local runs, without calling a model again; each
step's outcome, "ok" or why it failed, is written to live-langsmith.json and a failure
never stops the next variant. Without the key LangSmith is never contacted. Run `live` only
after explicit approval.
"""

from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from json import dumps
from os import environ
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from incident_responder.config import AppConfig, load_app_config
from incident_responder.evaluation.judges import LIVE_JUDGE_MODEL, OfflineJudge, live_judge
from incident_responder.evaluation.langsmith_port import LangSmithPort
from incident_responder.evaluation.record import RunRecord
from incident_responder.evaluation.runner import (
    CONFIG_ROOT,
    DEFAULT_OFFLINE_VARIANTS,
    VARIANTS,
    LiveModels,
    ModelSource,
    OfflineModels,
    Outcome,
    Results,
    Variant,
    estimate,
    results_table,
    run_matrix,
    write_results,
)
from incident_responder.scenarios import SCENARIOS, Scenario

APP_ROOT = CONFIG_ROOT.parent
DEFAULT_OUT = APP_ROOT.parents[1] / "docs" / "report" / "results"
DEFAULT_REGION = "us-east-1"
LANGSMITH_KEY = "LANGSMITH_API_KEY"
LANGSMITH_TRACING = "LANGSMITH_TRACING"
DEFAULT_TURN_MULTIPLIER = 1.5
OFFLINE_SOURCE = (
    "execução offline, com modelos roteirizados e juiz heurístico; "
    "valida o pipeline, não a qualidade do modelo"
)
LANGSMITH_STATUS = "live-langsmith.json"
DATASETS_STEP = "datasets"
OK = "ok"
REFUSED = 2
ABORTED = 1

LocalRun = tuple[RunRecord | None, Outcome]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line: 0 when results were written, 1 when aborted, 2 when refused."""
    args = _parser().parse_args(argv)
    scenarios = [SCENARIOS[name] for name in args.scenarios]
    if args.command == "offline":
        environ[LANGSMITH_TRACING] = "false"
        variants = args.variants or list(DEFAULT_OFFLINE_VARIANTS)
        results = run_matrix(
            scenarios, variants, models=OfflineModels(), judge=OfflineJudge(), on_outcome=_shown
        )
        _publish(results, args.out, "offline", OFFLINE_SOURCE)
        return 0
    return _live(args, scenarios, args.variants or list(VARIANTS))


def live_sources(region: str) -> tuple[ModelSource, BaseChatModel]:
    """The Bedrock models of config/app.yaml and the Nova Lite judge, in region."""
    return LiveModels(load_app_config(CONFIG_ROOT / "app.yaml"), region), live_judge(region)


def langsmith_port() -> LangSmithPort:
    """The port over a LangSmith client configured from the environment."""
    from langsmith import Client

    return LangSmithPort(Client())


def _parser() -> ArgumentParser:
    """The parser of the `offline` and `live` subcommands."""
    parser = ArgumentParser(prog="incident_responder.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("offline", help="run the matrix on scripted models")
    live = commands.add_parser("live", help="run the matrix on Amazon Bedrock (costs money)")
    for command in (offline, live):
        command.add_argument(
            "--scenarios", nargs="+", choices=sorted(SCENARIOS), default=sorted(SCENARIOS)
        )
        command.add_argument(
            "--variants",
            nargs="+",
            type=_variant,
            help="composition[/commander[/analyst]], e.g. single flat/plan-execute/strands",
        )
        command.add_argument("--out", type=Path, default=DEFAULT_OUT)
    live.add_argument("--live", action="store_true", help="really call Amazon Bedrock")
    live.add_argument("--yes", action="store_true", help="skip the confirmation")
    live.add_argument("--region", default=DEFAULT_REGION)
    live.add_argument(
        "--turn-multiplier",
        type=float,
        default=DEFAULT_TURN_MULTIPLIER,
        help="how many times the scripted path's model calls a live model is expected to make",
    )
    return parser


def _variant(text: str) -> Variant:
    """A --variants value as a Variant, an argparse error when it names none."""
    try:
        return Variant.parse(text)
    except ValueError as error:
        raise ArgumentTypeError(f"invalid variant {text}: {error}") from error


def _live(args: Namespace, scenarios: list[Scenario], variants: list[Variant]) -> int:
    """Refuse, estimate, confirm, run the live matrix and publish it, then report to LangSmith.

    LangSmith is contacted only when keyed and only after the results are written.
    """
    if not args.live:
        from sys import stderr

        print(
            "refusing: live experiments call Amazon Bedrock and cost money; "
            "re-run with --live after explicit approval",
            file=stderr,
        )
        return REFUSED
    traced = bool(environ.get(LANGSMITH_KEY))
    floor = estimate(scenarios, variants)
    likely = floor.scaled(args.turn_multiplier)
    print(
        f"Live experiment: {len(scenarios)} scenarios x {len(variants)} variants, "
        f"at least {floor.model_calls} model calls and {floor.judge_calls} judge calls, "
        f"at least {floor.cost_usd:.2f} USD at Amazon Nova on-demand prices; with "
        f"{args.turn_multiplier}x turns about {likely.model_calls} model calls and "
        f"{likely.cost_usd:.2f} USD (estimate)"
    )
    print(f"LangSmith: {'on' if traced else f'off ({LANGSMITH_KEY} not set)'}")
    if not args.yes and not _confirmed():
        print("aborted")
        return ABORTED
    models, judge = live_sources(args.region)
    runs: dict[str, dict[str, LocalRun]] = {}

    def kept(record: RunRecord | None, outcome: Outcome) -> None:
        runs.setdefault(outcome.variant, {})[outcome.scenario] = (record, outcome)

    results = run_matrix(
        scenarios, variants, models=models, judge=judge, on_outcome=_shown, on_run=kept
    )
    _publish(results, args.out, "live", _live_source(load_app_config(CONFIG_ROOT / "app.yaml")))
    if traced:
        _report_to_langsmith(variants, runs, judge, args.out)
    return 0


def _live_source(config: AppConfig) -> str:
    """The source label of a live experiment: its model ids, its date and its judge."""
    ids = ", ".join(f"{role} {model}" for role, model in config.models.items())
    day = datetime.now(UTC).date().isoformat()
    return f"execução ao vivo no Amazon Bedrock, {day}: modelos {ids}; juiz {LIVE_JUDGE_MODEL}"


def _report_to_langsmith(
    variants: list[Variant],
    runs: Mapping[str, Mapping[str, LocalRun]],
    judge: BaseChatModel,
    out: Path,
) -> dict[str, str]:
    """Upload the datasets and replay each variant's local runs as a LangSmith experiment.

    Every step is attempted and its outcome kept, "ok" or "failed: <error>": a failed
    upload ends the report, since no experiment has a dataset to run on, and a failed
    variant does not stop the next. The outcomes are printed and written to
    LANGSMITH_STATUS under out, and returned.
    """
    status: dict[str, str] = {}
    try:
        port = langsmith_port()
        port.upload_datasets()
        status[DATASETS_STEP] = OK
    except Exception as error:
        status[DATASETS_STEP] = _failure(error)
    if status[DATASETS_STEP] == OK:
        for variant in variants:
            done = runs.get(variant.name, {})
            try:
                port.evaluate(variant, replay_target(done), judge=judge, scenarios=tuple(done))
                status[variant.name] = OK
            except Exception as error:
                status[variant.name] = _failure(error)
    for step, outcome in status.items():
        print(f"LangSmith {step}: {outcome}")
    (out / LANGSMITH_STATUS).write_text(dumps(status, indent=2) + "\n")
    return status


def _failure(error: Exception) -> str:
    """A failed LangSmith step as `failed: Type: message`."""
    return f"failed: {type(error).__name__}: {error}"


def replay_target(
    runs: Mapping[str, LocalRun],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """The experiment target that answers each example with its scenario's local run.

    It returns `{"record", "scores", "eval_error"}`: the RunRecord and the local Scores as
    JSON, which the LangSmith evaluators report as they are, and why the evaluation crashed,
    when it did, in which case the evaluators report nothing rather than judge again. No
    model or judge is called. A run that crashed raises its error, so LangSmith records it
    on the example; a scenario never run raises KeyError.
    """

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        record, outcome = runs[inputs["scenario"]]
        if record is None:
            raise RuntimeError(outcome.error)
        return {
            "record": record.model_dump(mode="json"),
            "scores": [score.model_dump(mode="json") for score in outcome.scores],
            "eval_error": outcome.eval_error,
        }

    return target


def _confirmed() -> bool:
    """Whether the operator answers yes on the terminal; no on end of input."""
    try:
        return input("Run it? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _shown(outcome: Outcome) -> None:
    """Print one line of progress for outcome: ok, the run's error or the evaluation's."""
    if outcome.error is not None:
        status = outcome.error
    elif outcome.eval_error is not None:
        status = f"eval error: {outcome.eval_error}"
    else:
        status = OK
    print(f"{outcome.variant} {outcome.scenario}: {status}")


def _publish(results: Results, out: Path, name: str, source: str) -> None:
    """Write results labelled source under out and print the table and where it went."""
    markdown, data = write_results(results, out, name, source)
    print(results_table(results, source))
    print(f"wrote {markdown} and {data}")


if __name__ == "__main__":
    raise SystemExit(main())
