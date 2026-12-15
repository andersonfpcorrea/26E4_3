"""Command line entry point: `python -m incident_responder demo` runs an offline incident.

The demo wires the real actor tree, gateway, policy and Ledger over a simulated world with
scripted models, so a whole incident, its approval and its postmortem play out without a
network. Its defaults come from config/app.yaml; flags override them. What it prints about
the outcome is read from the Ledger, the record of the run, and from the notice escalation
sends the on-call human.
"""

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence

from primitives.actors import Actor
from primitives.composition import Composite
from primitives.ledger import EntryKind
from primitives.messages import Act, Message, TextPart, data_of, new_message
from primitives.tasks import TaskState

from incident_responder.budget import budget_status
from incident_responder.config import (
    AUTONOMIES,
    COMMANDERS,
    COMPOSITIONS,
    AppConfig,
    SloFile,
    load_app_config,
    load_slos,
)
from incident_responder.offline import (
    CONFIG_ROOT,
    KNOWLEDGE_ROOT,
    alarm_message,
    offline_system,
)
from incident_responder.scenarios import SCENARIOS
from incident_responder.simulation import SimulatedWorld
from incident_responder.system import System
from incident_responder.timeline import timeline

PROFILES = ("production", "demo")
MIN_WHO_WIDTH = 16
ESCALATION = "escalation"


class _Clock:
    """A fixed clock at the scenario's alarm time."""

    def __init__(self, now: float) -> None:
        self._now = now

    def __call__(self) -> float:
        return self._now


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 0 when the incident task completes, 1 when it does not.

    Every catalogue scenario has an offline script under every composition and commander.
    """
    defaults = load_app_config(CONFIG_ROOT / "app.yaml")
    return _demo(_parser(defaults).parse_args(argv), defaults)


def _parser(defaults: AppConfig) -> ArgumentParser:
    """The argument parser with its `demo` subcommand, defaulting to the app config."""
    parser = ArgumentParser(prog="incident_responder")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run an offline incident with scripted models")
    demo.add_argument("--scenario", choices=sorted(SCENARIOS), default="bad-deploy")
    demo.add_argument("--composition", choices=COMPOSITIONS, default=defaults.composition)
    demo.add_argument("--commander", choices=COMMANDERS, default=defaults.commander)
    demo.add_argument("--autonomy", choices=AUTONOMIES, default=defaults.autonomy)
    demo.add_argument("--profile", choices=PROFILES, default="production")
    answers = demo.add_mutually_exclusive_group()
    answers.add_argument("--auto-approve", action="store_true", help="approve every request")
    answers.add_argument("--auto-reject", action="store_true", help="reject every request")
    return parser


def _build(args: Namespace, config: AppConfig) -> tuple[System, SimulatedWorld, SloFile]:
    """The offline system, its simulated world and SLOs, at the scenario's alarm time."""
    slos = load_slos(CONFIG_ROOT / "slos.yaml", args.profile)
    system, world = offline_system(
        args.scenario,
        config,
        slos=slos,
        knowledge_root=KNOWLEDGE_ROOT,
        clock=_Clock(SCENARIOS[args.scenario].alarm_at),
    )
    return system, world, slos


def _demo(args: Namespace, defaults: AppConfig) -> int:
    """Play one incident, answering approvals as the flags or the terminal say."""
    config = defaults.model_copy(
        update={
            "composition": args.composition,
            "commander": args.commander,
            "autonomy": args.autonomy,
        }
    )
    system, world, slos = _build(args, config)
    scenario = SCENARIOS[args.scenario]
    task_id = f"demo-{args.scenario}"
    width = max(MIN_WHO_WIDTH, *(len(name) for name in _names(system.root)))
    print(
        f"Run: composition {config.composition}, commander {config.commander}, "
        f"autonomy {config.autonomy}"
    )
    _print_slo(world, slos, scenario.alarm_slo, scenario.alarm_at)
    print(f"Alarm: {scenario.alarm_slo} on {scenario.traffic.service} ({scenario.description})")
    shown = 0
    result = system.runtime.submit(alarm_message(scenario, task_id))
    notified: set[str] = set()
    escalations: list[Message] = []
    while True:
        shown = _print_timeline(system, task_id, shown, width)
        _print_notices(result.outbox, notified)
        escalations += [m for m in result.outbox if m.sender == ESCALATION and m.act is Act.INFORM]
        requests = [m for m in result.outbox if m.act is Act.REQUEST]
        if result.state is not TaskState.INPUT_REQUIRED or not requests:
            break
        for request in requests:
            approved = _decide(args, request)
            reply = new_message(
                task_id=task_id,
                sender=config.approver,
                recipient=request.sender,
                act=Act.APPROVE if approved else Act.REJECT,
                in_reply_to=request.id,
            )
            result = system.runtime.submit(reply)
    print(f"final state: {result.state}")
    print(f"serving: {world.as_world().deploys.current(scenario.traffic.service).version}")
    print(f"verified: {_recorded(system, task_id, 'monitor', 'verified')}")
    print(f"faithful: {_recorded(system, task_id, 'auditor', 'faithful')}")
    print(f"postmortem: {_recorded(system, task_id, 'reporter', 'postmortem_id')}")
    cause = _recorded(system, task_id, "consensus", "cause")
    score = _recorded(system, task_id, "consensus", "score")
    if isinstance(score, float):
        print(f"consensus: {cause} (score {score:.2f})")
    else:
        print("consensus: n/a")
    print(f"closing: {_recorded_text(system, task_id, 'closing')}")
    for notice in escalations:
        print(f"escalation to {notice.recipient}: {_text_of(notice)}")
    return 0 if result.state is TaskState.COMPLETED else 1


def _print_slo(world: SimulatedWorld, slos: SloFile, name: str, now: float) -> None:
    """Print the error budget position of the alarming SLO as the world shows it at now."""
    spec = slos.get(name)
    status = budget_status(spec, world.as_world().metrics.counts(spec, now))
    print(
        f"SLO {status.slo}: budget remaining {status.budget_remaining:.2%}, "
        f"burn 1h {status.burn_rate_1h:.1f}x, 5m {status.burn_rate_5m:.1f}x, "
        f"fast burn {status.fast_burn}, slow burn {status.slow_burn}"
    )


def _names(actor: Actor) -> list[str]:
    """The names of actor and of every actor under it."""
    children = actor.children if isinstance(actor, Composite) else ()
    return [actor.name, *(name for child in children for name in _names(child))]


def _print_timeline(system: System, task_id: str, shown: int, width: int) -> int:
    """Print the timeline rows after the first `shown` ones, who padded to width."""
    rows = timeline(system.ledger, task_id)
    for row in rows[shown:]:
        print(f"  {row.seq:>3} {row.who:<{width}} {row.what}")
    return len(rows)


def _print_notices(outbox: Sequence[Message], notified: set[str]) -> None:
    """Print each gateway notice of an effect for the on-call human once."""
    for message in outbox:
        if (
            message.act is Act.INFORM
            and message.sender != ESCALATION
            and message.id not in notified
        ):
            notified.add(message.id)
            data = data_of(message)
            print(f"notify: {data.get('capability')} on {_service(data)} by {message.sender}")


def _service(data: dict) -> str:
    """The service an effect call's arguments name."""
    return str(data.get("args", {}).get("service"))


def _decide(args: Namespace, request: Message) -> bool:
    """Answer one approval request from the flags, or by asking on stdin."""
    data = data_of(request)
    question = f"Approve {data.get('capability')} on {_service(data)}? [y/N] "
    if args.auto_approve or args.auto_reject:
        answer = args.auto_approve
        print(f"{question}{'y' if answer else 'n'}")
        return answer
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _text_of(message: Message) -> str:
    """The text parts of message joined by newlines."""
    return "\n".join(part.text for part in message.parts if isinstance(part, TextPart))


def _recorded_text(system: System, task_id: str, sender: str) -> str:
    """The text of the latest Ledger message sender recorded, or n/a."""
    text = "n/a"
    for entry in system.ledger.read(task_id):
        if entry.kind is EntryKind.MESSAGE and entry.payload["sender"] == sender:
            texts = [part["text"] for part in entry.payload["parts"] if part["kind"] == "text"]
            text = "\n".join(texts) or text
    return text


def _recorded(system: System, task_id: str, sender: str, key: str) -> object:
    """The value of key in the latest Ledger message sender recorded, or n/a."""
    value: object = "n/a"
    for entry in system.ledger.read(task_id):
        if entry.kind is EntryKind.MESSAGE and entry.payload["sender"] == sender:
            for part in entry.payload["parts"]:
                if part["kind"] == "data" and key in part["data"]:
                    value = part["data"][key]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
