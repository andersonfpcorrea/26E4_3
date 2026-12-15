"""The judges the LLM-as-judge evaluators are given: a fact-checking stand-in offline, Nova live.

OfflineJudge is not a language model. It is a deterministic heuristic that reads the same
prompt a hosted judge would and scores it from facts: a report by whether it names the
truth's cause, slice, mitigation and follow-ups (the weights of REPORT_RUBRIC), a claim by
the share of its evidence lines that cite a capability its actor called successfully. Its
reasons say so, so an offline table can never be mistaken for model-graded results.

live_judge is the hosted judge of the live experiments, Amazon Nova Lite on Bedrock
(ruling P5-R2); building it calls nothing.
"""

from json import JSONDecodeError, dumps, loads
from re import DOTALL, escape
from re import compile as regex
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from incident_responder.evaluation.record import dimensions_in

LIVE_JUDGE_MODEL = "amazon.nova-lite-v1:0"
OFFLINE = "offline heuristic judge, not an LLM"
FOLLOW_UPS = "follow-up"


class OfflineJudge(BaseChatModel):
    """A deterministic judge that grades reports and claims from facts, never by a model.

    It answers the strict `{"score", "reason"}` JSON the judge evaluators parse. A prompt
    with neither a report nor a claim to grade scores 0 with a reason saying so.
    """

    @property
    def _llm_type(self) -> str:
        """Identifier of this judge for LangChain tracing: offline, heuristic, not an LLM."""
        return "offline-heuristic-judge"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Grade the material in the last message and answer the verdict as JSON."""
        body = str(messages[-1].content) if messages else ""
        score, reason = _graded(body)
        answer = AIMessage(content=dumps({"score": round(score, 4), "reason": reason}))
        return ChatResult(generations=[ChatGeneration(message=answer)])


def live_judge(region: str) -> BaseChatModel:
    """Nova Lite on Bedrock in region as the judge of live experiments, at temperature 0."""
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model=LIVE_JUDGE_MODEL, region_name=region, temperature=0.0, max_tokens=512
    )


def _graded(body: str) -> tuple[float, str]:
    """The score and reason of the report or claim fenced in body."""
    report = _fenced(body, "report")
    if report is not None:
        return _report_score(_json(_fenced(body, "truth")), report)
    claim = _fenced(body, "claim")
    if claim is not None:
        return _claim_score(_json(claim), _json(_fenced(body, "calls")))
    return 0.0, f"{OFFLINE}: nothing to grade"


def _report_score(truth: Any, report: str) -> tuple[float, str]:
    """REPORT_RUBRIC's weights checked against the text: cause, slice, mitigation, follow-ups."""
    facts = truth if isinstance(truth, dict) else {}
    text = report.lower()
    cause = str(facts.get("cause", ""))
    dimensions = facts.get("dimensions") or {}
    action = facts.get("action")
    named = dimensions_in(report)
    sliced = (
        sum(named.get(key) == value for key, value in dimensions.items()) / len(dimensions)
        if dimensions
        else 1.0
    )
    mitigation = action.lower() in text if action else "none" in text or "no action" in text
    parts = {
        "cause named": 0.4 if cause and cause in text else 0.0,
        "slice named": 0.2 * sliced,
        "mitigation named": 0.2 if mitigation else 0.0,
        "follow-ups given": 0.2 if FOLLOW_UPS in text else 0.0,
    }
    notes = ", ".join(f"{name} {value:.2f}" for name, value in parts.items())
    return sum(parts.values()), f"{OFFLINE}: {notes}"


def _claim_score(claim: Any, calls: Any) -> tuple[float, str]:
    """The share of the claim's evidence lines citing a capability its actor called ok."""
    evidence = claim.get("evidence", []) if isinstance(claim, dict) else []
    called = {
        call.get("capability")
        for call in (calls if isinstance(calls, list) else [])
        if isinstance(call, dict) and call.get("status") == "ok"
    }
    if not evidence:
        return 0.0, f"{OFFLINE}: no evidence"
    cited = [str(line).split(":", 1)[0].strip() for line in evidence]
    unbacked = [name for name in cited if name not in called]
    score = (len(cited) - len(unbacked)) / len(cited)
    if unbacked:
        return score, f"{OFFLINE}: evidence cites calls not made ok: {', '.join(unbacked)}"
    return score, f"{OFFLINE}: every evidence line cites a call made ok"


def _fenced(body: str, tag: str) -> str | None:
    """The text fenced in <tag>...</tag> in body, its escaped closing sequences restored."""
    found = regex(f"<{escape(tag)}>\n(.*?)\n</{escape(tag)}>", DOTALL).search(body)
    return found.group(1).replace("<\\/", "</") if found else None


def _json(text: str | None) -> Any:
    """text parsed as JSON, None when absent or unreadable."""
    if text is None:
        return None
    try:
        return loads(text)
    except JSONDecodeError:
        return None
