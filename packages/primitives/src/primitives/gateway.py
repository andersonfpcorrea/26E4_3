from collections.abc import Callable, Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from primitives.capabilities import Capability, CapabilityRegistry, Mode
from primitives.ledger import EntryKind, LedgerStore, TracedLedger
from primitives.messages import APPROVAL_PREFIX, NOTIFY_PREFIX, Act, DataPart, Message, new_message
from primitives.policy import NO_URGENCY, AutonomyProfile, Decision, Outcome, Urgency, decide
from primitives.risk import RiskContext

NO_CONTEXT = RiskContext()

STRICTNESS: dict[Outcome, int] = {
    Outcome.ALLOW: 0,
    Outcome.NOTIFY: 1,
    Outcome.REQUIRE_APPROVAL: 2,
    Outcome.DENY: 3,
}


class CallResult(BaseModel, frozen=True):
    """Outcome of a gateway call as seen by the calling actor."""

    status: Literal["ok", "denied", "rejected", "refused", "error"]
    value: Any = None
    decision: Decision | None = None
    detail: str | None = None


class ApprovalRequest(BaseModel, frozen=True):
    """Interrupt payload asking the approver to approve or reject one effect call."""

    request: Message
    kind: Literal["approval"] = "approval"


RiskProvider = Callable[[str, str, Capability, Mapping[str, Any]], tuple[RiskContext, Urgency]]

NO_FACTS: Mapping[str, Any] = MappingProxyType({})

_MAX_DEPTH = 32


def no_risk_evidence(
    task_id: str, actor: str, capability: Capability, facts: Mapping[str, Any]
) -> tuple[RiskContext, Urgency]:
    """Risk provider for applications without evidence: unknown likelihood and no urgency."""
    return NO_CONTEXT, NO_URGENCY


class Gateway:
    """Single choke point through which capabilities are invoked.

    It enforces per-actor allow lists, validates arguments, applies the autonomy policy,
    pauses the LangGraph run for human approval when required, and executes effects with a
    write-ahead intent and a recorded outcome so that re-execution never repeats an effect.
    Every ledger write is keyed by call_id, which makes node re-execution after resume
    idempotent, and a call_id already recorded for another capability is refused as a conflict.

    Callers never supply risk evidence: the risk_provider derives it from the task, the actor,
    the capability and the shared facts of the calling node, which the core snapshots from the
    Blackboard rather than taking from the actor, typically together with the Ledger. Each
    policy record carries the evidence the decision rested on. An effect decided as notify is
    recorded in the Ledger as an inform message to the approver, which the runtime delivers.
    When trace_id is given, every record the gateway writes carries the trace it returns.
    """

    def __init__(
        self,
        *,
        registry: CapabilityRegistry,
        ledger: LedgerStore,
        profile_provider: Callable[[], AutonomyProfile],
        approver: str,
        risk_provider: RiskProvider | None = None,
        trace_id: Callable[[], str | None] | None = None,
    ) -> None:
        self._registry = registry
        self._ledger = ledger if trace_id is None else TracedLedger(ledger, trace_id)
        self._profile_provider = profile_provider
        self._approver = approver
        self._risk_provider = risk_provider if risk_provider is not None else no_risk_evidence

    @property
    def registry(self) -> CapabilityRegistry:
        """Capabilities this gateway can dispatch to."""
        return self._registry

    @property
    def ledger(self) -> LedgerStore:
        """Ledger receiving the gateway's policy, call and effect records."""
        return self._ledger

    def call(
        self,
        *,
        task_id: str,
        actor: str,
        allowed: Collection[str],
        name: str,
        args: Mapping[str, Any],
        call_id: str,
        facts: Mapping[str, Any] = NO_FACTS,
    ) -> CallResult:
        """Invoke capability name for actor within task_id, governed by policy and approvals.

        Must run inside a LangGraph node when approval may be required, because approval is
        obtained through interrupt(); call_id must be stable across re-executions of that node.
        facts are the shared facts of the calling node, handed to the risk provider as
        evidence; ActorContext passes the node's snapshot, never values an actor chose. An
        actor's call never counts as requested by a human, whatever the evidence says.
        """
        return self._dispatch(
            task_id, actor, allowed, name, args, call_id, human=False, facts=facts
        )

    def call_for_human(
        self,
        *,
        task_id: str,
        human: str,
        name: str,
        args: Mapping[str, Any],
        call_id: str,
    ) -> CallResult:
        """Invoke a capability a verified human asked for, assessed as requested by a human.

        Reserved for Ports, which authenticate the human before calling; actors use call.
        Any registered capability may be requested, and policy, approvals and idempotency
        apply exactly as for call. No node facts exist for a human request, so the risk
        provider receives none.
        """
        allowed = self._registry.names()
        return self._dispatch(
            task_id, human, allowed, name, args, call_id, human=True, facts=NO_FACTS
        )

    def _dispatch(
        self,
        task_id: str,
        actor: str,
        allowed: Collection[str],
        name: str,
        args: Mapping[str, Any],
        call_id: str,
        *,
        human: bool,
        facts: Mapping[str, Any],
    ) -> CallResult:
        """Refuse conflicting or disallowed calls, run queries and hand effects to policy."""
        if self._conflicts(task_id, call_id, name):
            self._ledger.append(
                task_id,
                EntryKind.POLICY,
                {"call_id": call_id, "capability": name, "refusal": "call-id-conflict"},
                dedupe_key=f"conflict:{call_id}:{name}",
            )
            return CallResult(status="error", detail="call-id-conflict")
        capability = self._registry.get(name) if name in allowed else None
        if capability is None:
            detail = "not-allowed" if name not in allowed else "unknown-capability"
            return self._record_call(
                task_id,
                actor,
                human,
                call_id,
                name,
                _jsonable(dict(args)),
                CallResult(status="refused", detail=detail),
            )
        try:
            parsed = capability.input_model.model_validate(dict(args))
        except ValidationError as exc:
            return self._record_call(
                task_id,
                actor,
                human,
                call_id,
                name,
                _jsonable(dict(args)),
                CallResult(status="error", detail=str(exc)),
            )
        if capability.mode is Mode.QUERY:
            return self._record_call(
                task_id,
                actor,
                human,
                call_id,
                name,
                parsed.model_dump(mode="json"),
                self._run(capability, parsed, None),
            )
        context, urgency = self._risk_provider(task_id, actor, capability, facts)
        context = context.model_copy(update={"requested_by_human": human})
        return self._effect(task_id, actor, call_id, capability, parsed, context, urgency)

    def _conflicts(self, task_id: str, call_id: str, name: str) -> bool:
        """Whether call_id is already recorded for a capability other than name."""
        for key in (f"call:{call_id}", f"effect:{call_id}", f"outcome:{call_id}"):
            entry = self._ledger.find(task_id, key)
            recorded = entry.payload.get("capability") if entry is not None else None
            if recorded is not None and recorded != name:
                return True
        return False

    def _effect(
        self,
        task_id: str,
        actor: str,
        call_id: str,
        capability: Capability,
        parsed: BaseModel,
        context: RiskContext,
        urgency: Urgency,
    ) -> CallResult:
        recorded = self._ledger.find(task_id, f"outcome:{call_id}")
        if recorded is not None:
            replayed = CallResult.model_validate(recorded.payload["result"])
            if replayed.decision is not None and replayed.decision.outcome is Outcome.NOTIFY:
                self._notify(
                    task_id, actor, call_id, capability, parsed, replayed.decision, replayed
                )
            return replayed
        if self._ledger.find(task_id, f"effect:{call_id}") is not None:
            return CallResult(status="error", detail="intent-without-outcome")
        decision = self._decision(task_id, call_id, capability, context, urgency)
        if decision.outcome is Outcome.DENY:
            return CallResult(status="denied", decision=decision)
        if decision.outcome is Outcome.REQUIRE_APPROVAL:
            reply = self._await_approval(task_id, actor, call_id, capability, parsed, decision)
            if reply.act is Act.REJECT:
                return CallResult(status="rejected", decision=decision, detail=reply.id)
        intent = self._ledger.append(
            task_id,
            EntryKind.EFFECT_INTENT,
            {
                "call_id": call_id,
                "actor": actor,
                "capability": capability.name,
                "args": parsed.model_dump(mode="json"),
            },
            dedupe_key=f"effect:{call_id}",
        )
        if intent is None:
            return CallResult(status="error", detail="intent-without-outcome")
        result, serialized = _recordable(self._run(capability, parsed, decision))
        self._ledger.append(
            task_id,
            EntryKind.EFFECT_OUTCOME,
            {"call_id": call_id, "capability": capability.name, "result": serialized},
            dedupe_key=f"outcome:{call_id}",
        )
        if decision.outcome is Outcome.NOTIFY:
            self._notify(task_id, actor, call_id, capability, parsed, decision, result)
        return result

    def restore_notices(self, task_id: str) -> None:
        """Record every notice the task owes for an effect performed under a notify decision.

        A crash between an effect's recorded outcome and its notice leaves the notice missing;
        when no replay of the call follows, for instance because the task was canceled
        meanwhile, the notice is rebuilt here from the recorded intent and outcome. Notices
        already recorded are left untouched.
        """
        for entry in self._ledger.read(task_id):
            if entry.kind is not EntryKind.EFFECT_OUTCOME:
                continue
            result = CallResult.model_validate(entry.payload["result"])
            call_id = entry.payload["call_id"]
            if result.decision is None or result.decision.outcome is not Outcome.NOTIFY:
                continue
            if self._ledger.find(task_id, f"{NOTIFY_PREFIX}{call_id}") is not None:
                continue
            intent = self._ledger.find(task_id, f"effect:{call_id}")
            capability = self._registry.get(entry.payload["capability"])
            if intent is None or capability is None:
                continue
            parsed = capability.input_model.model_validate(intent.payload["args"])
            actor = intent.payload["actor"]
            self._notify(task_id, actor, call_id, capability, parsed, result.decision, result)

    def _notify(
        self,
        task_id: str,
        actor: str,
        call_id: str,
        capability: Capability,
        parsed: BaseModel,
        decision: Decision,
        result: CallResult,
    ) -> None:
        """Record the approver's notice of a performed effect once, under notify:{call_id}.

        It is recorded after the effect, on every replay of its recorded outcome and by
        restore_notices, so a crash between the outcome and the notice never loses it.
        """
        notice = new_message(
            id=f"{NOTIFY_PREFIX}{call_id}",
            task_id=task_id,
            sender=actor,
            recipient=self._approver,
            act=Act.INFORM,
            parts=(DataPart(data=self._summary(call_id, capability, parsed, decision, result)),),
        )
        self._ledger.append(
            task_id,
            EntryKind.MESSAGE,
            notice.model_dump(mode="json"),
            dedupe_key=f"{NOTIFY_PREFIX}{call_id}",
        )

    def _decision(
        self,
        task_id: str,
        call_id: str,
        capability: Capability,
        context: RiskContext,
        urgency: Urgency,
    ) -> Decision:
        """Decide a call monotonically: re-execution may tighten the verdict, never loosen it.

        The first decision is recorded under policy:{call_id} with the evidence it rested on:
        decision_score, succeeded_before and backed of the risk context, fast_burn and
        budget_remaining of the urgency. On every re-execution the policy is evaluated again
        and the strictest of the recorded and fresh decisions wins; a stricter fresh decision
        is recorded, with its evidence, under policy-tightened:{call_id}:{outcome}.
        """
        fresh = decide(capability, context, self._profile_provider(), urgency)
        keys = [f"policy:{call_id}"] + [f"policy-tightened:{call_id}:{o.value}" for o in Outcome]
        entries = (self._ledger.find(task_id, key) for key in keys)
        recorded = [
            Decision.model_validate(entry.payload["decision"])
            for entry in entries
            if entry is not None
        ]
        evidence = {
            "decision_score": context.decision_score,
            "succeeded_before": context.succeeded_before,
            "backed": context.backed,
            "fast_burn": urgency.fast_burn,
            "budget_remaining": urgency.budget_remaining,
        }
        if not recorded:
            self._ledger.append(
                task_id,
                EntryKind.POLICY,
                {
                    "call_id": call_id,
                    "decision": fresh.model_dump(mode="json"),
                    "evidence": evidence,
                },
                dedupe_key=f"policy:{call_id}",
            )
            return fresh
        strictest = max(recorded, key=lambda d: STRICTNESS[d.outcome])
        if STRICTNESS[fresh.outcome] <= STRICTNESS[strictest.outcome]:
            return strictest
        self._ledger.append(
            task_id,
            EntryKind.POLICY,
            {
                "call_id": call_id,
                "decision": fresh.model_dump(mode="json"),
                "evidence": evidence,
                "tightened": True,
            },
            dedupe_key=f"policy-tightened:{call_id}:{fresh.outcome.value}",
        )
        return fresh

    def _await_approval(
        self,
        task_id: str,
        actor: str,
        call_id: str,
        capability: Capability,
        parsed: BaseModel,
        decision: Decision,
    ) -> Message:
        """Interrupt until the approver answers the request; every invalid reply is recorded."""
        request = new_message(
            id=f"{APPROVAL_PREFIX}{call_id}",
            task_id=task_id,
            sender=actor,
            recipient=self._approver,
            act=Act.REQUEST,
            parts=(DataPart(data=self._summary(call_id, capability, parsed, decision, None)),),
        )
        attempt = 0
        while True:
            raw = interrupt(ApprovalRequest(request=request))
            reply, reason = self._validate_reply(raw, request)
            if reply is not None:
                self._ledger.append(
                    task_id,
                    EntryKind.MESSAGE,
                    reply.model_dump(mode="json"),
                    dedupe_key=f"reply:{call_id}",
                )
                return reply
            self._ledger.append(
                task_id,
                EntryKind.POLICY,
                {"call_id": call_id, "refusal": reason, "reply": _jsonable(raw)},
                dedupe_key=f"refusal:{call_id}:{attempt}",
            )
            attempt += 1

    def _validate_reply(self, raw: Any, request: Message) -> tuple[Message | None, str]:
        """Accept only an approve or reject from the approver answering this request's task."""
        try:
            reply = raw if isinstance(raw, Message) else Message.model_validate(raw)
        except ValidationError:
            return None, "not-a-message"
        if reply.act not in (Act.APPROVE, Act.REJECT):
            return None, "wrong-act"
        if reply.in_reply_to != request.id:
            return None, "wrong-in-reply-to"
        if reply.sender != self._approver:
            return None, "wrong-sender"
        if reply.task_id != request.task_id:
            return None, "wrong-task"
        return reply, ""

    def _run(
        self, capability: Capability, parsed: BaseModel, decision: Decision | None
    ) -> CallResult:
        """Execute the handler, turning a raised exception into an error result.

        LangGraph control-flow signals such as interrupts propagate untouched.
        """
        try:
            value = capability.handler(parsed)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            return CallResult(
                status="error", decision=decision, detail=f"{type(exc).__name__}: {exc}"
            )
        return CallResult(status="ok", value=value, decision=decision)

    def report(
        self,
        *,
        task_id: str,
        actor: str,
        calls: Sequence[Mapping[str, Any]],
        origin: str,
        key: str,
    ) -> None:
        """Record calls actor reports were made outside the gateway, one REPORTED_CALL each.

        Each row is the reported call with `actor` and `origin` overwritten, so a report can
        never speak for another actor. Values JSON cannot hold, at any depth, are kept as
        their repr, so a malformed report never fails the write. key identifies the report;
        the n-th call is keyed reported:{key}:{n}, so recording the same report again adds
        nothing.
        """
        for index, call in enumerate(calls):
            self._ledger.append(
                task_id,
                EntryKind.REPORTED_CALL,
                {**_jsonable(dict(call)), "actor": actor, "origin": origin},
                dedupe_key=f"reported:{key}:{index}",
            )

    def _record_call(
        self,
        task_id: str,
        actor: str,
        human: bool,
        call_id: str,
        name: str,
        args: Any,
        result: CallResult,
    ) -> CallResult:
        """Record a non-effect call with who asked, its arguments, and return the result.

        actor is the calling actor, or the human for a Port's request, and human tells the
        two apart, so the record names its caller without parsing call ids.
        """
        result, serialized = _recordable(result)
        self._ledger.append(
            task_id,
            EntryKind.CAPABILITY_CALL,
            {
                "call_id": call_id,
                "actor": actor,
                "human": human,
                "capability": name,
                "args": args,
                "result": serialized,
            },
            dedupe_key=f"call:{call_id}",
        )
        return result

    def _summary(
        self,
        call_id: str,
        capability: Capability,
        parsed: BaseModel,
        decision: Decision,
        result: CallResult | None,
    ) -> dict[str, Any]:
        """Structured description of an effect call for approvers and notifications."""
        summary: dict[str, Any] = {
            "call_id": call_id,
            "capability": capability.name,
            "args": parsed.model_dump(mode="json"),
            "decision": decision.model_dump(mode="json"),
        }
        if result is not None:
            summary["result"] = result.model_dump(mode="json")
        return summary


def _recordable(result: CallResult) -> tuple[CallResult, dict[str, Any]]:
    """Pair a result's JSON form with the result rebuilt from it.

    A value that cannot be serialized becomes an error. The caller therefore receives exactly
    what a replay from the ledger returns, on the first call as on every later one.
    """
    try:
        serialized = result.model_dump(mode="json")
    except ValueError:
        failed = CallResult(
            status="error", decision=result.decision, detail="unserializable-result"
        )
        serialized = failed.model_dump(mode="json")
    return CallResult.model_validate(serialized), serialized


def _jsonable(value: Any, path: frozenset[int] = frozenset()) -> Any:
    """JSON-compatible form of an arbitrary value, at any depth, for the ledger.

    Models dump to JSON, mappings keep every entry under a string key (a key whose string
    form is taken gets a #n suffix), lists and tuples become lists, and anything else JSON
    cannot hold, a container seen again on its own path or nesting past _MAX_DEPTH is
    replaced by its repr, so the result always survives json.dumps.
    """
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    if (
        not isinstance(value, Mapping | list | tuple)
        or id(value) in path
        or len(path) >= _MAX_DEPTH
    ):
        return repr(value)
    inner = path | {id(value)}
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            result[_free_key(result, key if isinstance(key, str) else str(key))] = _jsonable(
                item, inner
            )
        return result
    return [_jsonable(item, inner) for item in value]


def _free_key(taken: Mapping[str, Any], key: str) -> str:
    """key, or key#n with the smallest n from 2 not already in taken."""
    if key not in taken:
        return key
    suffix = 2
    while f"{key}#{suffix}" in taken:
        suffix += 1
    return f"{key}#{suffix}"
