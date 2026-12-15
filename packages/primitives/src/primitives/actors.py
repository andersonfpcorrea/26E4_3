from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Protocol

from langgraph.types import interrupt
from pydantic import ValidationError

from primitives.capabilities import Mode
from primitives.gateway import CallResult, Gateway
from primitives.messages import Act, DataPart, Message, data_of, new_message
from primitives.state import Blackboard, latest_for
from primitives.watchdog import Watchdog, WatchdogExhausted

PRIVATE_PREFIX = "private."
REMOTE_ORIGIN = "remote"


def require_plain_name(name: str) -> None:
    """Refuse an actor name containing ".", which would blur the private memory namespace.

    Private keys are f"private.{actor}.{key}", so a dotted actor name could address another
    actor's memory; composition operators and compile_root call this for every actor.
    """
    if "." in name:
        raise ValueError(f"actor name {name!r} must not contain '.'")


def private_key(actor: str, key: str) -> str:
    """Fact key under which the actor's private memory entry key is stored."""
    return f"{PRIVATE_PREFIX}{actor}.{key}"


def shared_facts(facts: Mapping[str, Any]) -> dict[str, Any]:
    """The facts every actor may read: all of them except actors' private memory."""
    return {key: value for key, value in facts.items() if not key.startswith(PRIVATE_PREFIX)}


class ActorContext:
    """Per-invocation view an actor receives: its task, the current facts and governed calls.

    call is the actor's only way to invoke capabilities. It binds the task, the actor and the
    actor's declared capabilities, and derives a call id that is stable when the node
    re-executes after a resume: the n-th unkeyed call while handling one inbound message is
    always {actor}:{inbound_id}:{n}, so unkeyed calls must be issued in a deterministic order.
    An explicit key, such as a model's tool call id, is namespaced as {task_id}:{actor}:{key}.
    Without a gateway every call is refused. Every call hands the gateway a snapshot of the
    shared facts taken when the context was built, as risk evidence; changes the actor makes
    to facts never reach it.

    Facts are split in two views. facts holds the shared facts, readable by every actor.
    private holds this actor's own task-lifetime memory under plain key names; it is what
    earlier invocations stored with remember, and no other actor can read it. Values passed
    to remember during handle are persisted by the node once handle returns valid outputs;
    they must be JSON-serializable.

    An actor standing in for a peer that runs its own tools, such as a remote actor, reports
    the calls the peer says it made with report; the node hands them to the gateway once
    handle returns valid outputs, and the gateway records them as reported calls of this
    actor, never as calls it witnessed. Without a gateway they are not recorded.

    The gateway itself stays private: an actor can neither widen its declared capabilities
    nor act as a human through it.
    """

    def __init__(
        self,
        *,
        task_id: str,
        facts: Mapping[str, Any],
        actor: str,
        capabilities: Sequence[str] = (),
        inbound_id: str = "",
        gateway: Gateway | None = None,
    ) -> None:
        own = private_key(actor, "")
        self.task_id = task_id
        self.facts: Mapping[str, Any] = shared_facts(facts)
        self._evidence: Mapping[str, Any] = MappingProxyType(deepcopy(shared_facts(facts)))
        self._private = {
            key.removeprefix(own): value for key, value in facts.items() if key.startswith(own)
        }
        self._remembered: dict[str, Any] = {}
        self._reported: list[dict[str, Any]] = []
        self.actor = actor
        self.capabilities = tuple(capabilities)
        self.inbound_id = inbound_id
        self._gateway = gateway
        self._calls = 0

    @property
    def private(self) -> Mapping[str, Any]:
        """This actor's private memory, including values remembered during this invocation."""
        return {**self._private, **self._remembered}

    @property
    def remembered(self) -> dict[str, Any]:
        """Values remembered during this invocation, keyed by their fact keys."""
        return {private_key(self.actor, key): value for key, value in self._remembered.items()}

    def remember(self, key: str, value: Any) -> None:
        """Store value as this actor's private memory entry key for the rest of the task."""
        self._remembered[key] = value

    def report(self, calls: Sequence[Mapping[str, Any]]) -> None:
        """Report calls a remote peer made outside the gateway on this actor's behalf, for audit.

        Values must be JSON-serializable; they are recorded with this context's actor and the
        origin REMOTE_ORIGIN, whatever the calls say.
        """
        self._reported.extend(dict(call) for call in calls)

    @property
    def reported(self) -> list[dict[str, Any]]:
        """Calls reported during this invocation, in order."""
        return list(self._reported)

    @property
    def governed(self) -> bool:
        """Whether a gateway governs this invocation, so that call can reach capabilities."""
        return self._gateway is not None

    def call(self, name: str, args: Mapping[str, Any], *, key: str | None = None) -> CallResult:
        """Invoke a declared capability through the gateway under this actor's identity."""
        if self._gateway is None:
            return CallResult(status="refused", detail="no-gateway")
        if key is None:
            call_id = f"{self.actor}:{self.inbound_id}:{self._calls}"
            self._calls += 1
        else:
            call_id = f"{self.task_id}:{self.actor}:{key}"
        return self._gateway.call(
            task_id=self.task_id,
            actor=self.actor,
            allowed=self.capabilities,
            name=name,
            args=args,
            call_id=call_id,
            facts=self._evidence,
        )


class Actor(Protocol):
    """A named participant that turns an inbound message into zero or more outbound messages."""

    name: str
    capabilities: tuple[str, ...]

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Process one inbound message and return the messages to publish."""
        ...


class FunctionActor:
    """Actor backed by a plain function."""

    def __init__(
        self,
        name: str,
        fn: Callable[[Message, ActorContext], list[Message]],
        capabilities: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.capabilities = capabilities
        self._fn = fn

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Delegate handling to the wrapped function."""
        return self._fn(message, context)


class HumanActor:
    """Actor that pauses the run for a human and resumes with their reply.

    A reply is accepted only when its sender is this actor's name and it answers the
    inbound message; otherwise the run is interrupted again. Ports translate allowlisted
    platform identities into the reply's sender.
    """

    def __init__(self, name: str, capabilities: tuple[str, ...] = ()) -> None:
        self.name = name
        self.capabilities = capabilities

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Interrupt until a valid reply from this human arrives, then return it."""
        while True:
            reply = interrupt(message)
            if not isinstance(reply, Message):
                try:
                    reply = Message.model_validate(reply)
                except ValidationError:
                    continue
            if reply.sender == self.name and reply.in_reply_to == message.id:
                return [reply]


def answered(state: Blackboard, actor: str, inbound: Message) -> bool:
    """Whether the inbox already holds a message from the actor answering the inbound one."""
    return any(
        message.sender == actor and inbound.id in (message.in_reply_to, message.causal_parent)
        for message in state["inbox"]
    )


def as_node(
    actor: Actor,
    *,
    gateway: Gateway | None,
    watchdog: Watchdog | None = None,
) -> Callable[[Blackboard], dict[str, Any]]:
    """Adapt an actor into a LangGraph node over the Blackboard.

    The node handles the latest message addressed to the actor, appends its outputs to the
    inbox and publishes the structured data of its non-error outputs as facts prefixed with
    the actor name, except keys that would land in the private memory namespace. Values the
    actor remembered are stored as its private memory. Outputs must be sent by the actor
    within the node's task; otherwise they are all discarded, together with the remembered
    values and reported calls, and replaced by an `invalid-output` error to the original
    sender. When a watchdog is given, handling is supervised and exhaustion becomes an error
    message to the original sender. Calls the actor reported are handed to the gateway, which
    records them as reported calls of this actor. A message the actor has already answered,
    recognized by an output of the actor that replies to or is caused by it, is not handled
    again.

    A watchdog that retries may never supervise an actor declaring an effect capability of
    the gateway's registry, because an abandoned attempt and its retry could both perform the
    effect; such a pairing raises ValueError when the node is built.
    """
    if watchdog is not None and watchdog.max_attempts > 1 and _holds_effects(actor, gateway):
        raise ValueError(
            f"actor {actor.name} holds effect capabilities and cannot be retried by a watchdog"
        )

    def node(state: Blackboard) -> dict[str, Any]:
        inbound = latest_for(state, actor.name)
        if inbound is None or answered(state, actor.name, inbound):
            return {}
        task_id = state["task_id"]

        def attempt() -> tuple[list[Message], dict[str, Any], ActorContext]:
            context = ActorContext(
                task_id=task_id,
                facts=state["facts"],
                actor=actor.name,
                capabilities=actor.capabilities,
                inbound_id=inbound.id,
                gateway=gateway,
            )
            outputs = actor.handle(inbound, context)
            return outputs, context.remembered, context

        def failure(data: dict[str, Any]) -> list[Message]:
            return [
                new_message(
                    task_id=task_id,
                    sender=actor.name,
                    recipient=inbound.sender,
                    act=Act.ERROR,
                    parts=[DataPart(data=data)],
                    in_reply_to=inbound.id,
                    causal_parent=inbound.id,
                )
            ]

        reporter: ActorContext | None = None
        try:
            outputs, remembered, reporter = attempt() if watchdog is None else watchdog.run(attempt)
        except WatchdogExhausted as exhausted:
            outputs = failure({"error": "watchdog-exhausted", "attempts": exhausted.attempts})
            remembered = {}
        if any(o.sender != actor.name or o.task_id != task_id for o in outputs):
            outputs = failure({"error": "invalid-output"})
            remembered = {}
            reporter = None
        if reporter is not None and reporter.reported and gateway is not None:
            gateway.report(
                task_id=task_id,
                actor=actor.name,
                calls=reporter.reported,
                origin=REMOTE_ORIGIN,
                key=f"{actor.name}:{inbound.id}",
            )
        facts: dict[str, Any] = {}
        for output in outputs:
            if output.act is Act.ERROR:
                continue
            for key, value in data_of(output).items():
                facts[f"{actor.name}.{key}"] = value
        return {"inbox": outputs, "facts": {**shared_facts(facts), **remembered}}

    return node


def _holds_effects(actor: Actor, gateway: Gateway | None) -> bool:
    """Whether the actor declares a capability the gateway registers as an effect."""
    if gateway is None:
        return False
    declared = (gateway.registry.get(name) for name in actor.capabilities)
    return any(c is not None and c.mode is Mode.EFFECT for c in declared)
