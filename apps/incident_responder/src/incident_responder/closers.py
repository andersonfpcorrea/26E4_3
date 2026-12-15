"""The incident's model-driven closers: the remediator that acts, the auditor and the reporter.

The remediator holds the runbook search and the four mitigations, and nothing else; the risk
of each mitigation is judged by the gateway from the decision and the track record, never
by the remediator. The auditor holds no capability, so it can only judge. The reporter's
model only writes; its postmortem is stored by code under the task's own id in the agent
namespace of the corpus.
"""

from collections.abc import Mapping
from typing import Any

from langchain_core.language_models import BaseChatModel
from primitives.actors import ActorContext
from primitives.capabilities import CapabilityRegistry
from primitives.llm import LlmActor
from primitives.messages import Act, DataPart, Message, data_of, new_message

from incident_responder.capabilities import MAX_DOCUMENT_CHARACTERS
from incident_responder.prompts import AUDITOR, REMEDIATOR, REPORTER

REMEDIATOR_CAPABILITIES: tuple[str, ...] = (
    "search_knowledge",
    "deploy_freeze",
    "set_flag",
    "set_concurrency",
    "rollback",
)


def remediator(*, model: BaseChatModel, registry: CapabilityRegistry) -> LlmActor:
    """The `remediator` actor: applies the runbook mitigation of a decided cause, or nothing.

    It answers `{"action", "service", "at", "rationale"}`, action null when nothing was
    decided or the effect did not run.
    """
    return LlmActor(
        name="remediator",
        instructions=REMEDIATOR,
        model=model,
        capabilities=REMEDIATOR_CAPABILITIES,
        registry=registry,
    )


def auditor(*, model: BaseChatModel) -> LlmActor:
    """The `auditor` actor: Instruction Fidelity Auditing of the closing request.

    It compares the remediator's self-report with the Ledger-recorded actions, the decision
    and the cited runbook, and answers `{"faithful", "violations"}`.
    """
    return LlmActor(
        name="auditor",
        instructions=AUDITOR,
        model=model,
        capabilities=(),
        registry=CapabilityRegistry(()),
    )


_REPORT_SECTIONS: tuple[tuple[str, str, bool], ...] = (
    ("alarm", "intake", True),
    ("closing", "closing", True),
    ("verification", "monitor", False),
    ("audit", "auditor", False),
)


def report_brief(facts: Mapping[str, Any]) -> dict[str, Any]:
    """The postmortem writer's request, gathered from the task's shared facts.

    It answers `{"alarm", "closing", "verification", "audit"}`, each the facts of intake,
    closing, monitor and auditor with their actor prefix stripped. alarm and closing are
    objects, empty when their actor published nothing; verification and audit are null
    when the monitor or the auditor never answered, so a gap is never read as a pass.
    """
    brief: dict[str, Any] = {}
    for section, actor, always in _REPORT_SECTIONS:
        prefix = f"{actor}."
        found = {k.removeprefix(prefix): v for k, v in facts.items() if k.startswith(prefix)}
        brief[section] = found if found or always else None
    return brief


class Reporter:
    """The `reporter` actor: a model drafts the postmortem, the code stores it.

    The inbound message only triggers it: the model is shown report_brief of the task's
    shared facts, the alarm, the closing request, the verification and the audit, so the
    postmortem rests on the whole closing record whatever actor ran last. The model holds
    no capability and answers `{"summary", "postmortem"}`. The actor then
    ingests the postmortem itself with id `postmortem-<task_id>` of the task it serves,
    stored by the corpus as `agent/postmortem-<task_id>`, so the model can neither choose the
    id nor overwrite another task's postmortem. Text beyond the corpus limit is cut. It
    answers `{"summary", "postmortem_id"}`, postmortem_id being the stored id, or null when
    there was no postmortem text or the ingest did not succeed. A model failure is passed on
    unchanged.
    """

    name = "reporter"
    capabilities: tuple[str, ...] = ("ingest_document",)

    def __init__(self, model: BaseChatModel) -> None:
        self._writer = LlmActor(
            name=self.name,
            instructions=REPORTER,
            model=model,
            capabilities=(),
            registry=CapabilityRegistry(()),
        )

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Draft the postmortem with the model, ingest it and answer with its stored id."""
        request = message.model_copy(
            update={"parts": (DataPart(data=report_brief(context.facts)),)}
        )
        drafted = self._writer.handle(request, context)
        if len(drafted) != 1 or drafted[0].act is not Act.RESULT:
            return drafted
        draft = data_of(drafted[0])
        summary = draft.get("summary")
        text = draft.get("postmortem")
        stored = None
        if isinstance(text, str) and text.strip():
            result = context.call(
                "ingest_document",
                {"id": f"postmortem-{context.task_id}", "text": text[:MAX_DOCUMENT_CHARACTERS]},
            )
            value = result.value
            if result.status == "ok" and isinstance(value, Mapping):
                stored = value.get("id") if isinstance(value.get("id"), str) else None
        data = {
            "summary": summary if isinstance(summary, str) else None,
            "postmortem_id": stored,
        }
        return [
            new_message(
                task_id=message.task_id,
                sender=self.name,
                recipient=message.sender,
                act=Act.RESULT,
                parts=[DataPart(data=data)],
                in_reply_to=message.id,
                causal_parent=message.id,
            )
        ]


def reporter(*, model: BaseChatModel, registry: CapabilityRegistry) -> Reporter:
    """The `reporter` actor, whose postmortem is stored under the task's own id.

    registry must define ingest_document, as LlmActor requires of declared capabilities;
    a KeyError says otherwise.
    """
    if registry.get("ingest_document") is None:
        raise KeyError("actor reporter declares unknown capability ingest_document")
    return Reporter(model)
