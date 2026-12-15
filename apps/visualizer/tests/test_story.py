from incident_responder.timeline import Row
from visualizer.story import agent_graph, describe, phase


def _row(seq: int, kind: str, who: str, what: str) -> Row:
    return Row(seq=seq, kind=kind, who=who, what=what)


ROWS = [
    _row(1, "message", "cloudwatch", "cloudwatch -> incident request"),
    _row(2, "state", "runtime", "state working"),
    _row(3, "query", "metrics-analyst", "metrics-analyst query query_metrics"),
    _row(4, "reported", "events-analyst", "events-analyst reported query bubbleup"),
    _row(5, "message", "commander", "commander -> investigation delegate"),
    _row(6, "message", "skeptic", "skeptic -> scrutiny result"),
    _row(7, "policy", "gateway", "policy set_concurrency allow (C/3=9 medium)"),
    _row(8, "effect", "remediator", "effect set_concurrency intent"),
    _row(9, "effect", "remediator", "effect set_concurrency error"),
    _row(10, "message", "escalation", "escalation -> on-call inform"),
]


def test_rows_read_as_plain_portuguese() -> None:
    said = [describe(row) for row in ROWS]
    assert said[0] == "cloudwatch pede trabalho a incident"
    assert said[1] == "Agentes trabalhando"
    assert said[2] == "metrics-analyst consulta as métricas do serviço"
    assert said[3].endswith("(analista remoto, via A2A)")
    assert said[4] == "commander delega a tarefa a investigation"
    assert said[6] == "Gateway de política avalia set_concurrency: risco C/3=9 medium, permitido"
    assert said[8] == "remediator falhou ao executar set_concurrency"
    assert said[9] == "escalation avisa on-call"


def test_an_unknown_shape_is_shown_as_recorded() -> None:
    assert describe(_row(1, "other", "x", "something new")) == "something new"


def test_the_phase_follows_the_latest_actor_until_a_final_state() -> None:
    assert phase(ROWS[:4], "working").startswith("Investigação")
    assert phase(ROWS[:5], "working").startswith("Abertura")
    assert phase(ROWS[:6], "working").startswith("Debate")
    assert phase(ROWS[:9], "working").startswith("Remediação")
    assert phase(ROWS, "input-required") == "Aguardando aprovação humana"
    assert phase(ROWS, "completed") == "Incidente concluído"
    assert phase([], None) == "Aguardando um alarme"


def test_the_graph_highlights_the_latest_actor_and_links_the_gateway() -> None:
    dot = agent_graph(ROWS)
    assert dot.startswith("digraph agents {")
    assert '"escalation" [label="escalation", fillcolor="#f5a524"' in dot
    assert '"on-call" [label="on-call", shape=ellipse' in dot
    assert '"gateway" -> "remediator"' in dot
    assert '"metrics-analyst" [label="metrics-analyst\\n1 consulta"' in dot
    assert '"escalation" -> "on-call" [color="#f5a524", penwidth=2.6];' in dot


def test_an_empty_timeline_draws_an_empty_graph() -> None:
    assert agent_graph([]).endswith("}")
