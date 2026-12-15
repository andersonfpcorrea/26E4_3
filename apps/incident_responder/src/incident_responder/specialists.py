"""The investigation's model-driven specialists: three analysts and the skeptic.

Each analyst sees the incident through one lens and holds only the query capabilities of
that lens, so its claims stay independent of the others'. The skeptic holds every
investigation query, since refuting a claim may need any of them, but not the Ledger's
record of actions, which is the auditor's evidence.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from primitives.capabilities import CapabilityRegistry
from primitives.llm import LlmActor

from incident_responder.prompts import CHANGE, EVENTS, METRICS, SKEPTIC

INVESTIGATION_QUERIES: tuple[str, ...] = (
    "query_events",
    "bubbleup",
    "query_metrics",
    "budget_status",
    "list_deploys",
    "get_flags",
    "search_knowledge",
    "verify",
)

_ANALYSTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "metrics": (METRICS, ("query_metrics", "budget_status")),
    "change": (CHANGE, ("list_deploys", "get_flags")),
    "events": (EVENTS, ("query_events", "bubbleup")),
}


def analyst_brief(role: Literal["metrics", "change", "events"]) -> tuple[str, tuple[str, ...]]:
    """The instructions and query capabilities of the `<role>-analyst`, wherever it runs."""
    return _ANALYSTS[role]


def analyst(
    role: Literal["metrics", "change", "events"],
    *,
    model: BaseChatModel,
    registry: CapabilityRegistry,
) -> LlmActor:
    """The `<role>-analyst` actor, answering the claims contract from its own capabilities."""
    instructions, capabilities = analyst_brief(role)
    return LlmActor(
        name=f"{role}-analyst",
        instructions=instructions,
        model=model,
        capabilities=capabilities,
        registry=registry,
    )


def skeptic(*, model: BaseChatModel, registry: CapabilityRegistry) -> LlmActor:
    """The `skeptic` actor, judging each claim with every investigation query."""
    return LlmActor(
        name="skeptic",
        instructions=SKEPTIC,
        model=model,
        capabilities=INVESTIGATION_QUERIES,
        registry=registry,
    )
