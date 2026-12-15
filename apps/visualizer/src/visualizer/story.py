"""An incident's timeline told for people: plain-language lines, the phase, and the agent graph.

The Ledger rows are precise but terse (`deliberation -> scrutiny request`). This module turns
them into what a viewer can follow live: one Portuguese sentence per row, the phase the
incident is in, and a Graphviz picture of the agents that have spoken, with the most recent
hand-offs and the agent acting now highlighted. It reads only the rows, so it works the same
on the offline demo and the deployed responder.
"""

from re import compile

from incident_responder.timeline import Row

ARROW = compile(r"^(?P<src>\S+) -> (?P<dst>\S+) (?P<act>\S+)$")
POLICY = compile(r"^policy (?P<cap>\S+) (?P<outcome>\S+) \((?P<score>[^)]*)\)$")
EFFECT = compile(r"^effect (?P<cap>\S+) (?P<step>\S+)$")
QUERY = compile(r"^(?P<who>\S+) (?:reported )?query (?P<tool>\S+)$")
RECENT = 5
HUMANS = frozenset({"on-call", "operator"})
SOURCES = frozenset({"cloudwatch", "telegram"})
ACTS = {
    "request": "pede trabalho a",
    "result": "entrega o resultado a",
    "delegate": "delega a tarefa a",
    "error": "relata uma falha a",
    "inform": "avisa",
    "cancel": "cancela o pedido a",
}
TOOLS = {
    "budget_status": "o orçamento de erro do SLO",
    "query_metrics": "as métricas do serviço",
    "list_deploys": "os deploys recentes",
    "get_flags": "as feature flags",
    "search_knowledge": "a base de runbooks e postmortems",
    "query_events": "os logs de eventos",
    "bubbleup": "a comparação de dimensões (BubbleUp)",
    "list_actions": "as ações já executadas",
}
OUTCOMES = {
    "allow": "permitido",
    "notify": "permitido com aviso ao humano",
    "require-approval": "exige aprovação humana",
    "deny": "negado",
}
STEPS = {"intent": "vai executar", "ok": "executou com sucesso", "error": "falhou ao executar"}
STATES = {
    "submitted": "Incidente aberto",
    "working": "Agentes trabalhando",
    "input-required": "Aguardando aprovação humana",
    "completed": "Incidente concluído",
    "failed": "Incidente falhou",
    "rejected": "Ação rejeitada pelo humano",
    "canceled": "Incidente cancelado",
}
PHASES = (
    (
        frozenset({"closing", "auditor", "reporter", "escalation"}),
        "Fechamento: auditoria e relatório",
    ),
    (frozenset({"monitor"}), "Verificação: o SLO se recuperou?"),
    (
        frozenset({"remediation", "remediator", "briefing", "gateway"}),
        "Remediação: agir sob a política",
    ),
    (frozenset({"decision"}), "Decisão do comandante"),
    (
        frozenset({"scrutiny", "skeptic", "consensus", "collector"}),
        "Debate: o cético contesta, consenso",
    ),
    (
        frozenset(
            {
                "investigation",
                "deliberation",
                "analysts",
                "metrics-analyst",
                "change-analyst",
                "events-analyst",
            }
        ),
        "Investigação: especialistas em paralelo",
    ),
    (frozenset({"commander", "incident", "intake", "command"}), "Abertura: o comandante assume"),
)


def describe(row: Row) -> str:
    """One plain Portuguese sentence for a timeline row; the raw text when the shape is new."""
    arrow = ARROW.match(row.what)
    if arrow is not None:
        verb = ACTS.get(arrow["act"], arrow["act"])
        return f"{arrow['src']} {verb} {arrow['dst']}"
    policy = POLICY.match(row.what)
    if policy is not None:
        outcome = OUTCOMES.get(policy["outcome"], policy["outcome"])
        return f"Gateway de política avalia {policy['cap']}: risco {policy['score']}, {outcome}"
    effect = EFFECT.match(row.what)
    if effect is not None:
        step = STEPS.get(effect["step"], effect["step"])
        return f"{row.who} {step} {effect['cap']}"
    query = QUERY.match(row.what)
    if query is not None:
        where = TOOLS.get(query["tool"], query["tool"])
        remote = " (analista remoto, via A2A)" if " reported " in row.what else ""
        return f"{query['who']} consulta {where}{remote}"
    if row.kind == "state":
        state = row.what.removeprefix("state ")
        return STATES.get(state, row.what)
    return row.what


def phase(rows: list[Row], state: str | None) -> str:
    """The phase the incident is in, read from its state and the latest agent that acted."""
    if state in ("completed", "failed", "rejected", "canceled", "input-required"):
        return STATES[state]
    for row in reversed(rows):
        actor = _actor(row)
        for actors, name in PHASES:
            if actor in actors:
                return name
    return STATES.get(state or "", "Aguardando um alarme")


def agent_graph(rows: list[Row]) -> str:
    """Graphviz DOT of the agents and hand-offs so far, the latest ones highlighted.

    Every agent that sent or received a message is a node, labelled with how many tools it
    consulted; every hand-off is an edge. The last RECENT hand-offs are drawn bold and amber
    and the agent that acted last is filled amber, so the picture moves as the incident does.
    """
    edges: dict[tuple[str, str], int] = {}
    tools: dict[str, int] = {}
    nodes: list[str] = []
    gated = False
    for row in rows:
        arrow = ARROW.match(row.what)
        if row.kind == "effect" and gated:
            edges[("gateway", row.who)] = row.seq
            gated = False
        if arrow is not None:
            pair = (arrow["src"], arrow["dst"])
            edges[pair] = row.seq
            for name in pair:
                if name not in nodes:
                    nodes.append(name)
        elif QUERY.match(row.what) is not None or row.kind == "policy":
            who = "gateway" if row.kind == "policy" else row.who
            gated = gated or row.kind == "policy"
            tools[who] = tools.get(who, 0) + 1
            if who not in nodes:
                nodes.append(who)
    recent = {pair for pair, _ in sorted(edges.items(), key=lambda item: item[1])[-RECENT:]}
    current = _actor(rows[-1]) if rows else None
    lines = [
        "digraph agents {",
        'rankdir=LR; bgcolor="transparent"; pad=0.2;',
        'node [shape=box, style="rounded,filled", fillcolor="#1f2630", color="#3a4556", '
        'fontcolor="#e8ecf1", fontname="Helvetica", fontsize=12];',
        'edge [color="#4b5768", fontcolor="#9fb3c8", fontname="Helvetica", '
        "fontsize=10, arrowsize=0.7];",
    ]
    for name in nodes:
        label = name if name not in tools else f"{name}\\n{_count(tools[name])}"
        style = _node_style(name, current)
        lines.append(f'"{name}" [label="{label}"{style}];')
    for (src, dst), _ in edges.items():
        style = ' [color="#f5a524", penwidth=2.6]' if (src, dst) in recent else ""
        lines.append(f'"{src}" -> "{dst}"{style};')
    lines.append("}")
    return "\n".join(lines)


def _count(calls: int) -> str:
    """How many tool calls an agent made, in Portuguese."""
    return "1 consulta" if calls == 1 else f"{calls} consultas"


def _node_style(name: str, current: str | None) -> str:
    """The extra DOT attributes of a node: amber when acting now, distinct for people and alarms."""
    if name == current:
        return ', fillcolor="#f5a524", fontcolor="#111111", color="#f5a524"'
    if name in HUMANS:
        return ', shape=ellipse, fillcolor="#2b5c3f", color="#3fa66b"'
    if name in SOURCES:
        return ', shape=ellipse, fillcolor="#5c2b2b", color="#c95050"'
    if name == "gateway":
        return ', shape=hexagon, fillcolor="#3b2f5c", color="#8a6fd1"'
    return ""


def _actor(row: Row) -> str:
    """The agent a row shows acting: the sender of a message, else the row's author."""
    arrow = ARROW.match(row.what)
    return arrow["src"] if arrow is not None else row.who
