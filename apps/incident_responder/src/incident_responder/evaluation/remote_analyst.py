"""The Strands events analyst served in-process over A2A, for experiments that compare frameworks.

in_process_analyst serves the real analyst application (aws.analyst_server.create_app) on an
in-memory HTTP transport and returns the RemoteFactory build_root uses for a remote events
analyst, so a run exercises the A2A round trip, the claims contract and the reported-call
trace exactly as a deployed peer would, without a network. ScriptedStrandsModel replays the
offline events-analyst script as Strands turns; live experiments give the analyst a Bedrock
model instead. Importing this module loads Strands, so callers import it only for a run that
needs the Strands analyst.
"""

from collections.abc import AsyncIterator, Callable, Sequence
from functools import partial
from json import dumps
from typing import Any

from langchain_core.messages import AIMessage
from primitives.knowledge import KnowledgeStore
from primitives_aws.a2a import RemoteActor, unsigned
from starlette.testclient import TestClient
from strands.models.model import Model

from incident_responder.autonomy import AutonomyState
from incident_responder.aws.analyst_server import CAPABILITIES, create_app
from incident_responder.capabilities import build_registry
from incident_responder.config import SloFile
from incident_responder.topologies import RemoteFactory
from incident_responder.world import World

LOCAL_URL = "http://analyst.local/"

Turn = str | list[tuple[str, str, dict[str, Any]]]


class ScriptedStrandsModel(Model):
    """A Strands model replaying turns: a list of (id, tool, args) calls, or the final text.

    The last turn repeats once the script is exhausted, like the LangChain scripted model.
    """

    def __init__(self, turns: Sequence[Turn]) -> None:
        """Replay turns in order."""
        self._turns = list(turns)
        self._played = 0

    def update_config(self, **model_config: Any) -> None:
        """Accept and ignore configuration: the script decides every answer."""

    def get_config(self) -> dict[str, Any]:
        """No configuration."""
        return {}

    async def structured_output(
        self, output_model: Any, prompt: Any, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Unsupported: the analyst never asks for structured output."""
        raise NotImplementedError("scripted Strands models answer text and tool calls only")
        yield

    async def stream(
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream the next turn as Strands events: text, or tool uses ending the turn."""
        turn = self._turns[min(self._played, len(self._turns) - 1)]
        self._played += 1
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(turn, str):
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": turn}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        for call_id, name, args in turn:
            yield {
                "contentBlockStart": {"start": {"toolUse": {"toolUseId": call_id, "name": name}}}
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": dumps(args)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def strands_turns(messages: Sequence[AIMessage]) -> list[Turn]:
    """The Strands turns playing a LangChain script: tool calls stay calls, answers stay text."""
    return [
        [(call["id"] or "", call["name"], call["args"]) for call in message.tool_calls]
        if message.tool_calls
        else message.text
        for message in messages
    ]


def in_process_analyst(
    *,
    models: Callable[[], Model],
    world: World,
    knowledge: KnowledgeStore,
    slos: SloFile,
    clock: Callable[[], float],
) -> RemoteFactory:
    """The remote events analyst served in-process over world, each request on a fresh model.

    The peer holds its own registry of the events queries over world, as the deployed peer
    holds one over the orders service, with the most cautious autonomy since it never acts.
    """
    registry = build_registry(
        world=world,
        knowledge=knowledge,
        slos=slos,
        autonomy=AutonomyState("cautious"),
        clock=clock,
    )
    app = create_app(models=models, registry=registry.subset(CAPABILITIES))
    return partial(RemoteActor, url=LOCAL_URL, signer=unsigned, client=TestClient(app))
