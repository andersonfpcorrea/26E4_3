from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from primitives.actors import (
    Actor,
    ActorContext,
    as_node,
    require_plain_name,
    shared_facts,
)
from primitives.gateway import Gateway
from primitives.messages import Act, DataPart, Message, Part, TextPart, data_of, new_message
from primitives.state import Blackboard
from primitives.watchdog import Watchdog

Node = Callable[[Blackboard], dict[str, Any]]

_FINISH = "@finish"


class Inherit(Enum):
    """Marker for a composite that supervises its children with its parent's watchdog."""

    WATCHDOG = "inherit"


INHERIT = Inherit.WATCHDOG

WatchdogSetting = Watchdog | None | Inherit

Build = Callable[[Gateway | None, Watchdog | None], CompiledStateGraph]


class Composite:
    """An actor assembled from other actors and executed as a LangGraph graph.

    Inside the graph, messages travel by address over the shared Blackboard: the composite
    hands work to a child by addressing a new message to it, and children reply to whoever
    addressed them. The child whose answer is the composite's answer is addressed on behalf
    of the composite's caller, so its reply leaves the composite untouched; any other final
    answer still addressed inside is re-addressed to the caller as a result. Messages a
    child addresses to anyone outside the composite, such as an approver, pass through.

    A composite holds no gateway or watchdog of its own: its graph is compiled for the ones
    the enclosing root supplies, so a single gateway and watchdog govern the whole tree. A
    composite's watchdog setting, when not INHERIT, replaces the inherited watchdog for its
    entire subtree, and None runs that subtree unsupervised.
    """

    def __init__(
        self,
        name: str,
        children: Sequence[Actor],
        build: Build,
        watchdog: WatchdogSetting = INHERIT,
    ) -> None:
        self.name = name
        self.capabilities = tuple(
            dict.fromkeys(capability for child in children for capability in child.capabilities)
        )
        self.members = frozenset({name}).union(*(names_of(child) for child in children))
        self._children = tuple(children)
        self._build = build
        self._watchdog = watchdog

    @property
    def children(self) -> tuple[Actor, ...]:
        """The direct children in composition order: a supervise lead first, a fanout join last."""
        return self._children

    @property
    def watchdog(self) -> WatchdogSetting:
        """The composite's own watchdog setting: INHERIT, a replacement watchdog, or None."""
        return self._watchdog

    def graph(self, gateway: Gateway | None, watchdog: Watchdog | None) -> CompiledStateGraph:
        """Compile the composite's graph with every descendant governed by gateway and watchdog.

        The composite's own watchdog setting takes precedence over the inherited watchdog.
        """
        effective = watchdog if isinstance(self._watchdog, Inherit) else self._watchdog
        return self._build(gateway, effective)

    def handle(self, message: Message, context: ActorContext) -> list[Message]:
        """Run the composite on one message and return what it addressed outside itself.

        Run standalone, the children run without a gateway, so every capability call they
        make is refused, and only the composite's own watchdog setting supervises them. A
        gateway reaches children only when the tree is compiled by compile_root, which keeps
        an actor from running effects under children it defines at run time.
        """
        final = self.graph(None, None).invoke(
            {"task_id": context.task_id, "inbox": [message], "facts": dict(context.facts)}
        )
        return [output for output in final["inbox"][1:] if output.recipient not in self.members]


def names_of(actor: Actor) -> frozenset[str]:
    """Return every address an actor answers for, including a composite's members."""
    if isinstance(actor, Composite):
        return actor.members
    return frozenset({actor.name})


def child_node(
    actor: Actor, *, gateway: Gateway | None = None, watchdog: Watchdog | None = None
) -> Node:
    """Adapt an actor into a Blackboard node, running a composite as a nested graph.

    The gateway and watchdog are handed down the whole tree when the node is built. A
    composite's graph is invoked from inside the node so that it inherits the parent run's
    checkpointer and interrupts, and only the messages and the facts it changed flow back, so
    parallel siblings do not overwrite each other. Like any actor node, it does nothing when no
    message awaits the composite or it has already acted on the latest one.
    """
    if not isinstance(actor, Composite):
        return as_node(actor, gateway=gateway, watchdog=watchdog)
    graph = actor.graph(gateway, watchdog)

    def node(state: Blackboard) -> dict[str, Any]:
        if not _awaits(state, actor):
            return {}
        before = state["facts"]
        final = graph.invoke(state)
        changed = {
            key: value
            for key, value in final["facts"].items()
            if key not in before or before[key] != value
        }
        return {"inbox": final["inbox"][len(state["inbox"]) :], "facts": changed}

    return node


def _awaits(state: Blackboard, composite: Composite) -> bool:
    inbox = state["inbox"]
    for index in range(len(inbox) - 1, -1, -1):
        message = inbox[index]
        if message.recipient == composite.name and message.sender not in composite.members:
            return not any(
                later.sender in composite.members or later.recipient in composite.members
                for later in inbox[index + 1 :]
            )
    return False


class _Scope:
    """Addressing rules shared by the nodes of one composite's graph."""

    def __init__(self, name: str, children: Sequence[Actor]) -> None:
        require_plain_name(name)
        for child in children:
            require_plain_name(child.name)
        self.name = name
        self.children: dict[str, Actor] = {}
        for child in children:
            if child.name in self.children or child.name == name:
                raise ValueError(f"duplicate actor name in composite {name}: {child.name}")
            self.children[child.name] = child
        self.members = frozenset({name}).union(*(names_of(child) for child in children))

    def inbound_index(self, state: Blackboard) -> int:
        """Index of the latest message addressed to the composite from outside it."""
        inbox = state["inbox"]
        for index in range(len(inbox) - 1, -1, -1):
            if inbox[index].recipient == self.name and inbox[index].sender not in self.members:
                return index
        raise LookupError(f"no message addressed to composite {self.name}")

    def inbound(self, state: Blackboard) -> Message:
        """The message that activated the composite."""
        return state["inbox"][self.inbound_index(state)]

    def dispatch_index(self, state: Blackboard, child: str) -> int:
        """Index of the latest message handing work to a child in this activation, or -1."""
        inbox = state["inbox"]
        names = names_of(self.children[child])
        start = self.inbound_index(state)
        for index in range(len(inbox) - 1, start, -1):
            if inbox[index].recipient == child and inbox[index].sender not in names:
                return index
        return -1

    def reply(self, state: Blackboard, child: str) -> Message | None:
        """The child's latest answer since it was last handed work.

        An answer is addressed within the composite or to its caller; messages the child
        addressed to third parties, such as approval requests, pass through and never count.
        """
        start = self.dispatch_index(state, child)
        if start < 0:
            return None
        names = names_of(self.children[child])
        caller = self.inbound(state).sender
        for message in reversed(state["inbox"][start + 1 :]):
            if (
                message.sender in names
                and message.recipient not in names
                and (message.recipient in self.members or message.recipient == caller)
            ):
                return message
        return None

    def last_active(self, state: Blackboard) -> str | None:
        """The child most recently handed work in this activation."""
        ranked = [(self.dispatch_index(state, child), child) for child in self.children]
        index, child = max(ranked, default=(-1, None))
        return child if index >= 0 else None

    def inside(self, message: Message | None) -> bool:
        """Whether a message exists and is addressed to someone within the composite."""
        return message is not None and message.recipient in self.members

    def send(
        self,
        state: Blackboard,
        child: str,
        parts: Sequence[Part],
        cause: Message,
        *,
        for_caller: bool = False,
    ) -> dict[str, Any]:
        """Hand work to a child, on behalf of the caller when the child's reply is the answer."""
        sender = self.inbound(state).sender if for_caller else self.name
        message = new_message(
            task_id=state["task_id"],
            sender=sender,
            recipient=child,
            act=Act.REQUEST,
            parts=parts,
            causal_parent=cause.id,
        )
        return {"inbox": [message]}

    def answer(
        self, state: Blackboard, act: Act, parts: Sequence[Part], cause: Message
    ) -> dict[str, Any]:
        """Address the composite's own answer to its caller."""
        inbound = self.inbound(state)
        message = new_message(
            task_id=state["task_id"],
            sender=self.name,
            recipient=inbound.sender,
            act=act,
            parts=parts,
            in_reply_to=inbound.id,
            causal_parent=cause.id,
        )
        return {"inbox": [message]}

    def fail(self, state: Blackboard, error: str) -> dict[str, Any]:
        """Answer the caller with an error naming why the composite could not proceed."""
        return self.answer(state, Act.ERROR, [DataPart(data={"error": error})], self.inbound(state))

    def finish(self, state: Blackboard) -> dict[str, Any]:
        """Re-address the last active child's reply to the caller unless it already left."""
        child = self.last_active(state)
        output = self.reply(state, child) if child is not None else None
        if output is None or not self.inside(output):
            return {}
        return self.answer(state, Act.RESULT, output.parts, output)


def _builder(scope: _Scope, gateway: Gateway | None, watchdog: Watchdog | None) -> StateGraph:
    builder = StateGraph(Blackboard)
    for child in scope.children.values():
        builder.add_node(child.name, child_node(child, gateway=gateway, watchdog=watchdog))
    builder.add_node(_FINISH, scope.finish)
    builder.add_edge(_FINISH, END)
    return builder


def sequence(
    name: str, actors: Sequence[Actor], *, watchdog: WatchdogSetting = INHERIT
) -> Composite:
    """Compose actors into a pipeline where each receives the previous one's output.

    The pipeline stops early when a step produces nothing for the composite or addresses
    its output outside the composite; the last step's reply is the composite's answer.
    """
    scope = _Scope(name, actors)
    names = [actor.name for actor in actors]

    def build(gateway: Gateway | None, watchdog: Watchdog | None) -> CompiledStateGraph:
        builder = _builder(scope, gateway, watchdog)
        for position, child in enumerate(names):

            def hand_over(state: Blackboard, position: int = position, child: str = child):
                source = (
                    scope.inbound(state)
                    if position == 0
                    else scope.reply(state, names[position - 1])
                )
                return scope.send(
                    state, child, source.parts, source, for_caller=position == len(names) - 1
                )

            builder.add_node(f"@{child}", hand_over)
            builder.add_edge(f"@{child}", child)
            if position + 1 < len(names):

                def proceed(
                    state: Blackboard, child: str = child, after: str = f"@{names[position + 1]}"
                ):
                    return after if scope.inside(scope.reply(state, child)) else _FINISH

                builder.add_conditional_edges(child, proceed, [f"@{names[position + 1]}", _FINISH])
            else:
                builder.add_edge(child, _FINISH)
        builder.add_edge(START, f"@{names[0]}" if names else _FINISH)
        return builder.compile()

    return Composite(name, actors, build, watchdog)


def route(
    name: str,
    chooser: Callable[[Message, Mapping[str, Any]], str],
    actors: Sequence[Actor],
    *,
    watchdog: WatchdogSetting = INHERIT,
) -> Composite:
    """Compose actors so that a chooser picks the single one that handles each request.

    The chooser sees the request and the current shared facts and names a child; naming an
    unknown child answers the caller with an `unknown-route` error.
    """
    scope = _Scope(name, actors)

    def choose(state: Blackboard) -> dict[str, Any]:
        inbound = scope.inbound(state)
        choice = chooser(inbound, shared_facts(state["facts"]))
        if choice not in scope.children:
            return scope.fail(state, "unknown-route")
        return scope.send(state, choice, inbound.parts, inbound, for_caller=True)

    def chosen(state: Blackboard) -> str:
        recipient = state["inbox"][-1].recipient
        return recipient if recipient in scope.children else END

    def build(gateway: Gateway | None, watchdog: Watchdog | None) -> CompiledStateGraph:
        builder = _builder(scope, gateway, watchdog)
        builder.add_node("@route", choose)
        builder.add_edge(START, "@route")
        builder.add_conditional_edges("@route", chosen, [*scope.children, END])
        for child in scope.children:
            builder.add_edge(child, _FINISH)
        return builder.compile()

    return Composite(name, actors, build, watchdog)


def fanout(
    name: str,
    actors: Sequence[Actor],
    join: Actor,
    *,
    watchdog: WatchdogSetting = INHERIT,
) -> Composite:
    """Compose actors that all work on the same request in parallel, then a join that merges.

    The join receives one message whose data holds, in child order, each child's structured
    result under `results` and its text under `texts`; the join's reply is the answer.
    """
    scope = _Scope(name, [*actors, join])
    names = [actor.name for actor in actors]

    def scatter(state: Blackboard) -> dict[str, Any]:
        inbound = scope.inbound(state)
        sent = [scope.send(state, child, inbound.parts, inbound)["inbox"][0] for child in names]
        return {"inbox": sent}

    def gather(state: Blackboard) -> dict[str, Any]:
        replies = [scope.reply(state, child) for child in names]
        payload = {
            "results": [data_of(reply) if reply is not None else {} for reply in replies],
            "texts": [_text_of(reply) for reply in replies],
        }
        inbound = scope.inbound(state)
        return scope.send(state, join.name, [DataPart(data=payload)], inbound, for_caller=True)

    def build(gateway: Gateway | None, watchdog: Watchdog | None) -> CompiledStateGraph:
        builder = _builder(scope, gateway, watchdog)
        builder.add_node("@scatter", scatter)
        builder.add_node("@gather", gather)
        builder.add_edge(START, "@scatter")
        for child in names:
            builder.add_edge("@scatter", child)
        builder.add_edge(names or "@scatter", "@gather")
        builder.add_edge("@gather", join.name)
        builder.add_edge(join.name, _FINISH)
        return builder.compile()

    return Composite(name, [*actors, join], build, watchdog)


def critique(
    name: str,
    producer: Actor,
    critic: Actor,
    accept: Callable[[Message], bool],
    max_rounds: int = 3,
    *,
    revise: Callable[[Message, Message], Sequence[Part]] | None = None,
    watchdog: WatchdogSetting = INHERIT,
) -> Composite:
    """Compose a producer and a critic that refine a draft until it is accepted.

    Each round the producer drafts (first from the request, then from the critic's feedback)
    and the critic reviews the draft. The loop ends when accept approves the critique or
    after max_rounds rounds; the answer is the producer's last draft with its data extended
    by the number of rounds taken. revise, when given, writes each redraft request from the
    original request and the rejected feedback, so a producer that needs the task itself,
    not only the critique, sees both; without it the producer redrafts from the feedback.
    """
    scope = _Scope(name, [producer, critic])

    def rounds(state: Blackboard) -> int:
        start = scope.inbound_index(state)
        return sum(
            1
            for message in state["inbox"][start + 1 :]
            if message.recipient == producer.name and message.sender == name
        )

    def draft(state: Blackboard) -> dict[str, Any]:
        feedback = scope.reply(state, critic.name)
        if feedback is None:
            inbound = scope.inbound(state)
            return scope.send(state, producer.name, inbound.parts, inbound)
        parts = feedback.parts if revise is None else revise(scope.inbound(state), feedback)
        return scope.send(state, producer.name, parts, feedback)

    def review(state: Blackboard) -> dict[str, Any]:
        output = scope.reply(state, producer.name)
        return scope.send(state, critic.name, output.parts, output)

    def drafted(state: Blackboard) -> str:
        return "@review" if scope.inside(scope.reply(state, producer.name)) else "@result"

    def reviewed(state: Blackboard) -> str:
        feedback = scope.reply(state, critic.name)
        if not scope.inside(feedback) or accept(feedback) or rounds(state) >= max_rounds:
            return "@result"
        return "@draft"

    def result(state: Blackboard) -> dict[str, Any]:
        output = scope.reply(state, producer.name)
        if output is None or not scope.inside(output):
            return {}
        parts = [part for part in output.parts if not isinstance(part, DataPart)]
        parts.append(DataPart(data={**data_of(output), "rounds": rounds(state)}))
        return scope.answer(state, Act.RESULT, parts, output)

    def build(gateway: Gateway | None, watchdog: Watchdog | None) -> CompiledStateGraph:
        builder = StateGraph(Blackboard)
        builder.add_node(producer.name, child_node(producer, gateway=gateway, watchdog=watchdog))
        builder.add_node(critic.name, child_node(critic, gateway=gateway, watchdog=watchdog))
        builder.add_node("@draft", draft)
        builder.add_node("@review", review)
        builder.add_node("@result", result)
        builder.add_edge(START, "@draft")
        builder.add_edge("@draft", producer.name)
        builder.add_conditional_edges(producer.name, drafted, ["@review", "@result"])
        builder.add_edge("@review", critic.name)
        builder.add_conditional_edges(critic.name, reviewed, ["@draft", "@result"])
        builder.add_edge("@result", END)
        return builder.compile()

    return Composite(name, [producer, critic], build, watchdog)


def supervise(
    name: str,
    lead: Actor,
    members: Sequence[Actor],
    max_turns: int = 10,
    *,
    watchdog: WatchdogSetting = INHERIT,
) -> Composite:
    """Compose a lead that delegates to members until it produces the result.

    The lead receives the request on behalf of the caller. Every `delegate` message it
    addresses to a member runs that member, whose reply returns to the lead; any other
    answer ends the loop. max_turns bounds the delegations: a lead attempting more than
    max_turns delegations in one activation answers the caller with a `max-turns` error.
    When the loop cannot advance, because a member gives the lead no reply or a lead run
    produces no new answer, it ends with a `no-progress` error. The lead must be a simple
    actor, because a composite lead's delegations could not be told apart from its internal
    traffic; a composite lead raises ValueError.

    A composite member answers through its own last child, so before the lead sees that
    answer it is relabeled: a copy from the member's name, replying to the delegation and
    caused by the original, reaches the lead. Leads therefore always hear from the members
    they delegated to.
    """
    if isinstance(lead, Composite):
        raise ValueError(
            f"supervise {name} needs a simple actor as lead, not composite {lead.name}"
        )
    scope = _Scope(name, [lead, *members])
    member_names = [member.name for member in members]
    composites = {member.name for member in members if isinstance(member, Composite)}

    def brief(state: Blackboard) -> dict[str, Any]:
        inbound = scope.inbound(state)
        return scope.send(state, lead.name, inbound.parts, inbound, for_caller=True)

    def delegations(state: Blackboard) -> int:
        start = scope.inbound_index(state)
        return sum(
            1
            for message in state["inbox"][start + 1 :]
            if message.sender == lead.name
            and message.act is Act.DELEGATE
            and message.recipient in member_names
        )

    def next_step(state: Blackboard) -> str:
        output = scope.reply(state, lead.name)
        if output is None:
            return "@stalled"
        if output.act is not Act.DELEGATE or output.recipient not in member_names:
            return _FINISH
        if delegations(state) > max_turns:
            return "@exhausted"
        return output.recipient

    def returned(state: Blackboard, member: str) -> str:
        output = scope.reply(state, member)
        if output is None or output.recipient != lead.name:
            return "@stalled"
        if output.sender != member:
            return f"@as-{member}"
        return lead.name

    def relabel(state: Blackboard, member: str) -> dict[str, Any]:
        output = scope.reply(state, member)
        delegation = state["inbox"][scope.dispatch_index(state, member)]
        message = new_message(
            task_id=state["task_id"],
            sender=member,
            recipient=lead.name,
            act=output.act,
            parts=output.parts,
            in_reply_to=delegation.id,
            causal_parent=output.id,
        )
        return {"inbox": [message]}

    def build(gateway: Gateway | None, watchdog: Watchdog | None) -> CompiledStateGraph:
        builder = _builder(scope, gateway, watchdog)
        builder.add_node("@brief", brief)
        builder.add_node("@exhausted", lambda state: scope.fail(state, "max-turns"))
        builder.add_node("@stalled", lambda state: scope.fail(state, "no-progress"))
        builder.add_edge(START, "@brief")
        builder.add_edge("@brief", lead.name)
        builder.add_conditional_edges(
            lead.name, next_step, [*member_names, "@exhausted", "@stalled", _FINISH]
        )
        builder.add_edge("@exhausted", END)
        builder.add_edge("@stalled", END)
        for member in member_names:
            targets = [lead.name, "@stalled"]
            if member in composites:
                relabeled = f"@as-{member}"
                builder.add_node(relabeled, lambda state, member=member: relabel(state, member))
                builder.add_edge(relabeled, lead.name)
                targets.append(relabeled)
            builder.add_conditional_edges(
                member, lambda state, member=member: returned(state, member), targets
            )
        return builder.compile()

    return Composite(name, [lead, *members], build, watchdog)


def compile_root(
    actor: Actor,
    checkpointer: BaseCheckpointSaver,
    *,
    gateway: Gateway | None = None,
    watchdog: Watchdog | None = None,
) -> CompiledStateGraph:
    """Compile a durable top-level graph whose single node runs the actor.

    The gateway and watchdog reach every actor in the tree, subject to the watchdog settings
    of the composites along the way. The checkpointer makes the whole run, including nested
    composites, resumable after interrupts such as approvals and human replies. A simple
    actor whose name contains "." raises ValueError; composites refuse such names when built.
    """
    require_plain_name(actor.name)
    builder = StateGraph(Blackboard)
    builder.add_node(actor.name, child_node(actor, gateway=gateway, watchdog=watchdog))
    builder.add_edge(START, actor.name)
    builder.add_edge(actor.name, END)
    return builder.compile(checkpointer=checkpointer)


def _text_of(message: Message | None) -> str:
    if message is None:
        return ""
    return "\n".join(part.text for part in message.parts if isinstance(part, TextPart))
