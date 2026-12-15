"""The LangSmith port: our datasets and evaluators in LangSmith, through an injected client.

upload_datasets keeps the two LangSmith datasets equal to the repository's: it creates each
by name when missing, adds the examples it lacks and updates the ones whose inputs, outputs
or metadata changed, recognising an example by the `key` in its metadata (the scenario name,
or `question-<index>` for retrieval), so running it twice changes nothing. Examples
LangSmith holds that the repository no longer has are left alone.

evaluate runs langsmith.evaluate on the incidents dataset for one variant, with one
LangSmith evaluator per key of KEYS answering `{"key", "score", "comment"}`. When the target
already scored the run and returned its Scores under `scores`, the evaluator reports that
Score, so the judge runs once and LangSmith shows exactly the local numbers; when it says
under `eval_error` that the local evaluation crashed, no feedback is given, so a harness or
judge fault is neither judged again nor scored; otherwise it runs our evaluator of that key
on the RunRecord under `record` against the example's truth.
A None score (not applicable, not measured) gives no feedback at all rather than a zero.
Nothing here touches the network on import or construction: every call goes through the
client given, and langsmith itself is imported only when the default evaluate function is
first used.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel

from incident_responder.evaluation.datasets import (
    INCIDENT_DATASET,
    RETRIEVAL_DATASET,
    incident_examples,
    retrieval_examples,
)
from incident_responder.evaluation.evaluators import KEYS, Score, evaluate_key
from incident_responder.evaluation.record import RunRecord
from incident_responder.evaluation.runner import Variant
from incident_responder.scenarios import GroundTruth

PROJECT = "26E4_3"
KEY = "key"
DESCRIPTIONS: dict[str, str] = {
    INCIDENT_DATASET: "Incident scenarios of the orders service with their ground truth.",
    RETRIEVAL_DATASET: "On-call questions and the corpus documents that answer them.",
}

LangSmithEvaluator = Callable[[Any, Any], dict[str, Any]]


class DatasetClient(Protocol):
    """The part of langsmith.Client the port uses."""

    def has_dataset(self, *, dataset_name: str) -> bool:
        """Whether a dataset called dataset_name exists."""
        ...

    def read_dataset(self, *, dataset_name: str) -> Any:
        """The dataset called dataset_name."""
        ...

    def create_dataset(self, dataset_name: str, *, description: str | None = None) -> Any:
        """A new dataset called dataset_name."""
        ...

    def list_examples(self, dataset_id: Any = None, **kwargs: Any) -> Iterable[Any]:
        """The examples of the dataset dataset_id."""
        ...

    def create_examples(self, *, dataset_id: Any, examples: Sequence[Mapping[str, Any]]) -> Any:
        """Add examples, dicts of inputs, outputs and metadata, to dataset_id."""
        ...

    def update_example(
        self,
        example_id: Any,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> Any:
        """Replace the inputs, outputs and metadata of example_id."""
        ...


class LangSmithPort:
    """Our datasets and evaluators in LangSmith through client.

    evaluate is the function experiments run through, langsmith.evaluate by default.
    """

    def __init__(
        self, client: DatasetClient, *, evaluate: Callable[..., Any] | None = None
    ) -> None:
        """Talk to LangSmith through client and run experiments through evaluate."""
        self._client = client
        self._evaluate = evaluate

    def upload_datasets(self) -> dict[str, Any]:
        """Create or update the incidents and retrieval datasets; their ids by name."""
        incidents = _keyed(incident_examples(), _scenario_key)
        retrieval = _keyed(retrieval_examples(), _question_key)
        return {
            INCIDENT_DATASET: self._sync(INCIDENT_DATASET, incidents),
            RETRIEVAL_DATASET: self._sync(RETRIEVAL_DATASET, retrieval),
        }

    def evaluate(
        self,
        variant: Variant,
        target: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        judge: BaseChatModel,
        scenarios: Sequence[str] | None = None,
    ) -> Any:
        """Run target over the incidents dataset as variant's experiment, graded by our keys.

        target receives an example's inputs and returns `{"record": RunRecord as JSON}`,
        with `"scores"`, its Scores as JSON, when it scored the run itself, and
        `"eval_error"` when its own evaluation crashed.
        scenarios limits the experiment to those scenarios' examples; by default it covers
        the whole dataset. The experiment's name starts with the project and the variant.
        """
        evaluate = self._evaluate or _langsmith_evaluate()
        data: Any = INCIDENT_DATASET
        if scenarios is not None:
            chosen = set(scenarios)
            dataset = self._client.read_dataset(dataset_name=INCIDENT_DATASET)
            data = [
                example
                for example in self._client.list_examples(dataset_id=dataset.id)
                if (example.metadata or {}).get(KEY) in chosen
            ]
        return evaluate(
            target,
            data=data,
            evaluators=langsmith_evaluators(judge, variant.composition),
            experiment_prefix=f"{PROJECT}-{variant.slug}",
            description=f"Incident responder variant {variant.name}",
            metadata={
                "variant": variant.name,
                "composition": variant.composition,
                "commander": variant.commander,
                "analyst": variant.analyst,
            },
            client=self._client,
            max_concurrency=0,
        )

    def _sync(self, name: str, examples: list[dict[str, Any]]) -> Any:
        """Make dataset name hold examples: create it and missing examples, update changed ones."""
        client = self._client
        if client.has_dataset(dataset_name=name):
            dataset = client.read_dataset(dataset_name=name)
        else:
            dataset = client.create_dataset(name, description=DESCRIPTIONS[name])
        stored = {
            (example.metadata or {}).get(KEY): example
            for example in client.list_examples(dataset_id=dataset.id)
        }
        missing = []
        for example in examples:
            found = stored.get(example["metadata"][KEY])
            if found is None:
                missing.append(example)
            elif _differs(found, example):
                client.update_example(
                    found.id,
                    inputs=example["inputs"],
                    outputs=example["outputs"],
                    metadata=example["metadata"],
                )
        if missing:
            client.create_examples(dataset_id=dataset.id, examples=missing)
        return dataset.id


def langsmith_evaluators(judge: BaseChatModel, composition: str) -> list[LangSmithEvaluator]:
    """One LangSmith evaluator `(run, example)` per key of KEYS, named after its key."""
    return [_evaluator(key, judge, composition) for key in KEYS]


def _evaluator(key: str, judge: BaseChatModel, composition: str) -> LangSmithEvaluator:
    """The LangSmith evaluator of key: our Score as feedback, none when it is None."""

    def evaluator(run: Any, example: Any) -> dict[str, Any]:
        outputs = run.outputs or {}
        if outputs.get("eval_error"):
            return {"results": []}
        score = _reported(outputs.get("scores"), key)
        if score is None:
            recorded = outputs.get("record")
            if recorded is None:
                return {"results": []}
            record = RunRecord.model_validate(recorded)
            truth = GroundTruth.model_validate(example.outputs)
            score = evaluate_key(key, record, truth, judge=judge, composition=composition)
        if score.value is None:
            return {"results": []}
        return {"key": key, "score": score.value, "comment": score.comment}

    evaluator.__name__ = key
    return evaluator


def _reported(scores: Any, key: str) -> Score | None:
    """The Score of key among the target's own scores, None when it gave none for key."""
    if not isinstance(scores, list):
        return None
    for raw in scores:
        score = Score.model_validate(raw)
        if score.key == key:
            return score
    return None


def _keyed(
    examples: list[dict[str, Any]], key_of: Callable[[dict[str, Any]], str]
) -> list[dict[str, Any]]:
    """examples with their identifying key added to their metadata."""
    return [
        {**example, "metadata": {**example["metadata"], KEY: key_of(example)}}
        for example in examples
    ]


def _scenario_key(example: dict[str, Any]) -> str:
    """An incident example's key: its scenario's name."""
    return str(example["inputs"]["scenario"])


def _question_key(example: dict[str, Any]) -> str:
    """A retrieval example's key: its position in the retrieval set."""
    return f"question-{example['metadata']['index']}"


def _differs(stored: Any, example: Mapping[str, Any]) -> bool:
    """Whether stored no longer holds example's inputs, outputs or metadata.

    Metadata LangSmith adds on its own, such as the split, is not ours to compare.
    """
    metadata = stored.metadata or {}
    return (
        stored.inputs != example["inputs"]
        or stored.outputs != example["outputs"]
        or any(metadata.get(name) != value for name, value in example["metadata"].items())
    )


def _langsmith_evaluate() -> Callable[..., Any]:
    """langsmith.evaluate, imported on first use."""
    from langsmith import evaluate

    return evaluate
