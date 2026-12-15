from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field, PrivateAttr


class ScriptedChatModel(BaseChatModel):
    """Offline chat model that replays a fixed script of responses.

    Responses are returned in order and the last one repeats once the script is exhausted.
    Every prompt received is recorded in seen, so tests and graders can inspect exactly what
    the model was shown. Tool binding is accepted and ignored, since the script already
    decides which tools are called.
    """

    responses: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    _position: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        """Identifier of this model family for LangChain tracing."""
        return "scripted"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Return the model itself; the script is independent of the bound tools."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Record the prompt and answer with the next scripted response."""
        self.seen.append(list(messages))
        index = min(self._position, len(self.responses) - 1)
        self._position += 1
        response = self.responses[index].model_copy(update={"id": None}, deep=True)
        return ChatResult(generations=[ChatGeneration(message=response)])
