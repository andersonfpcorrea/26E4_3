"""The evaluation datasets: incident scenarios with their ground truth and a retrieval set.

Both datasets are typed data in the repository and render to LangSmith examples, dicts of
`inputs`, `outputs` and `metadata` that survive a JSON round trip. Retrieval expectations
name whole corpus documents by the id ingest_corpus gives them (`runbooks/<stem>` or
`postmortems/<stem>`), the `document_id` every retrieved Passage carries, so they stay valid
whatever the chunker's boundaries are.
"""

from typing import Any

from pydantic import BaseModel

from incident_responder.scenarios import SCENARIOS

INCIDENT_DATASET = "26E4_3-incidents"
RETRIEVAL_DATASET = "26E4_3-retrieval"


class RetrievalCase(BaseModel, frozen=True):
    """A question an on-call engineer asks and the corpus documents that answer it."""

    question: str
    expected: tuple[str, ...]


RETRIEVAL: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        question="Checkout 5xx errors jumped right after a release and concentrate on one "
        "build_id. How do I mitigate?",
        expected=("runbooks/bad-deploy-rollback",),
    ),
    RetrievalCase(
        question="Slow checkouts all carry fault_flags=slow_inventory while availability is "
        "healthy. What should I change?",
        expected=(
            "runbooks/latency-feature-flag",
            "postmortems/2026-05-04-slow-inventory-flag",
        ),
    ),
    RetrievalCase(
        question="Events show ddb_outcome throttled and ProvisionedThroughputExceededException "
        "errors on checkout writes. How do I stop it?",
        expected=("runbooks/dynamodb-throttling",),
    ),
    RetrievalCase(
        question="During a promotion API Gateway returns 429 and cold starts are "
        "over-represented while DynamoDB is fine. What is wrong?",
        expected=("runbooks/capacity-concurrency",),
    ),
    RetrievalCase(
        question="An alarm fired but budget_status shows neither fast nor slow burn. "
        "Is this an incident?",
        expected=("runbooks/alarm-triage",),
    ),
    RetrievalCase(
        question="Which bubbleup dimension at the top maps to which canonical cause key?",
        expected=("runbooks/alarm-triage",),
    ),
    RetrievalCase(
        question="What burn rate thresholds and windows define a fast burn and a slow burn "
        "for the orders SLOs?",
        expected=("runbooks/error-budget-policy",),
    ),
    RetrievalCase(
        question="How do I stop the pipeline from redeploying a faulty build, and when may "
        "that block be lifted?",
        expected=("runbooks/deploy-freeze-policy",),
    ),
    RetrievalCase(
        question="How should a new feature flag be rolled out to customers, and who owns it?",
        expected=("runbooks/flag-hygiene",),
    ),
    RetrievalCase(
        question="Is it safe to raise Lambda concurrency while DynamoDB is throttling writes?",
        expected=("runbooks/dynamodb-throttling", "runbooks/capacity-concurrency"),
    ),
    RetrievalCase(
        question="The error budget of orders is exhausted. Can we keep releasing?",
        expected=("runbooks/error-budget-policy", "runbooks/deploy-freeze-policy"),
    ),
    RetrievalCase(
        question="Has enabling an inventory stock check behind a flag slowed checkouts before?",
        expected=("postmortems/2026-05-04-slow-inventory-flag",),
    ),
)


def incident_examples() -> list[dict[str, Any]]:
    """Every scenario as a LangSmith example, by name: the alarm in, the ground truth out."""
    return [
        {
            "inputs": {
                "scenario": scenario.name,
                "alarm_slo": scenario.alarm_slo,
                "service": scenario.traffic.service,
                "alarm_at": scenario.alarm_at,
            },
            "outputs": scenario.truth.model_dump(mode="json"),
            "metadata": {
                "dataset": INCIDENT_DATASET,
                "family": scenario.family,
                "seed": scenario.seed,
                "description": scenario.description,
            },
        }
        for scenario in (SCENARIOS[name] for name in sorted(SCENARIOS))
    ]


def retrieval_examples() -> list[dict[str, Any]]:
    """Every retrieval case as a LangSmith example: the question in, the documents out."""
    return [
        {
            "inputs": {"question": case.question},
            "outputs": {"expected": list(case.expected)},
            "metadata": {"dataset": RETRIEVAL_DATASET, "index": index},
        }
        for index, case in enumerate(RETRIEVAL)
    ]
