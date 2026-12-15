"""The visualizer's one screen: an incident as the on-call human watches and answers it.

render draws every panel from an InspectionClient alone, so the same screen shows the
offline demo and the deployed responder: the alarming SLO's error budget and burn rates
with a sparkline of how they moved while the screen was open, the autonomy profile in
force, the recent incidents, the selected incident's timeline with its LangSmith trace
links, and the approval requests it waits on, each with its risk and Approve and Reject
buttons naming the request. The live panels refresh on their own every few seconds.

The screen keeps in the session state only what it needs between reruns: the selected
incident, the sparkline samples, the requests it showed, the outcome of the last answer
and when the scenario last stepped. render never stores the client it is given; signed
clients, and the credentials they sign with, are never in session state (the app keeps
the offline scenario there, which signs nothing).
"""

from time import monotonic
from typing import Protocol

import streamlit as st
from incident_responder.budget import BudgetStatus
from incident_responder.inspection import (
    AutonomyView,
    IncidentView,
    InspectionClient,
    InspectionError,
    PendingView,
    TimelineView,
)

from visualizer.story import agent_graph, describe, phase

TITLE = "Incident responder"
FEED = 12
REFRESH_SECONDS = 5.0
MAX_INCIDENTS = 20
HISTORY = 60
HISTORY_KEY = "viz_history"
ANSWER_KEY = "viz_answer"
SHOWN_KEY = "viz_shown_requests"
DECISIONS = ("approve", "reject")
INCIDENT_KEY = "incident"
AUTOPLAY_KEY = "autoplay"
ADVANCE_KEY = "advance"
STEPPED_KEY = "viz_stepped_at"
DUE_FRACTION = 0.8
FORBIDDEN = 403
FORBIDDEN_HINT = "Check your AWS credentials and region; the API requires IAM."
WINDOWS = (("1h", "burn_rate_1h"), ("5m", "burn_rate_5m"), ("6h", "burn_rate_6h"))
WINDOWS_SLOW = (("30m", "burn_rate_30m"),)


class Stepper(Protocol):
    """A scenario the screen plays forward one step at a time, as the offline demo does."""

    alarmed: bool

    @property
    def stage(self) -> str:
        """Where the scenario is, in a few words."""
        ...

    def advance(self) -> None:
        """Play the next step; nothing once the scenario has no more steps."""
        ...


def configure_page() -> None:
    """Set the wide layout and the browser title the screen is recorded in."""
    st.set_page_config(page_title=TITLE, layout="wide")


def render(
    client: InspectionClient,
    *,
    slo: str | None = None,
    refresh: float | None = REFRESH_SECONDS,
    source: str = "",
    stepper: Stepper | None = None,
    autoplay: bool = False,
) -> None:
    """Draw the screen over client, the live panels refreshed every refresh seconds.

    slo names the SLO to watch, else the selected incident's; source says in the caption
    what the screen is connected to; refresh None never refreshes on a timer. With a
    stepper, the live panels start with its controls: Next step plays one step and, with
    Autoplay on (autoplay sets its start), one step is played per refresh period. The page
    layout is the caller's to set, once, with configure_page.
    """
    st.title(TITLE)
    if source:
        st.caption(f"Mode: {source}")
    live = st.fragment(_live, run_every=refresh)
    live(client, slo, stepper, autoplay, refresh or REFRESH_SECONDS)


def _live(
    client: InspectionClient,
    slo: str | None,
    stepper: Stepper | None,
    autoplay: bool,
    period: float,
) -> None:
    """The panels that follow the responder, read afresh on every run."""
    if stepper is not None:
        _scenario(stepper, autoplay, period)
    try:
        _answer_clicked(client)
        found = client.incidents(limit=MAX_INCIDENTS)
        selected = _select(found)
        watched = slo or (selected.slo if selected is not None else None)
        status = client.slo(watched) if watched is not None else None
        profile = client.autonomy()
        view = client.timeline(selected.task_id) if selected is not None else None
        pending = client.pending(selected.task_id) if selected is not None else []
    except InspectionError as error:
        hint = f" {FORBIDDEN_HINT}" if error.status == FORBIDDEN else ""
        st.error(f"The responder could not be read: {error}.{hint}")
        return
    _story_panel(view)
    budget, autonomy = st.columns([3, 1])
    with budget:
        _slo_panel(watched, status)
    with autonomy:
        _autonomy_panel(profile)
    _incidents_panel(found)
    left, right = st.columns([3, 2])
    with left:
        _timeline_panel(view)
    with right:
        _approvals_panel(pending)


def _story_panel(view: TimelineView | None) -> None:
    """The incident told live: its phase, the agent graph, and the latest steps in plain words."""
    if view is None or not view.rows:
        return
    st.subheader(phase(view.rows, view.state))
    graph, feed = st.columns([3, 2])
    with graph:
        st.graphviz_chart(agent_graph(view.rows), width="stretch")
    with feed:
        st.markdown("**Agora, do mais recente ao mais antigo**")
        for row in reversed(view.rows[-FEED:]):
            st.markdown(f"`{row.seq}` {describe(row)}")


def _scenario(stepper: Stepper, autoplay: bool, period: float) -> None:
    """The scenario's controls, autoplaying one step when a refresh period has passed.

    Steps are timed from the last one, whoever played it, so a click on Next step, or any
    other rerun of the panels, never plays a second step in the same period. The controls
    are drawn after the step, so Next step is disabled as soon as there is none left.
    """
    stage, step, play = st.columns([4, 1, 1], vertical_alignment="center")
    playing = play.toggle("Autoplay", value=autoplay, key=AUTOPLAY_KEY)
    stepped = st.session_state.get(STEPPED_KEY)
    if playing and (stepped is None or monotonic() - stepped >= period * DUE_FRACTION):
        _step(stepper)
    stage.info(stepper.stage)
    step.button(
        "Next step",
        key=ADVANCE_KEY,
        on_click=_step,
        args=(stepper,),
        disabled=stepper.alarmed,
    )


def _step(stepper: Stepper) -> None:
    """Play one step of the scenario and note when."""
    stepper.advance()
    st.session_state[STEPPED_KEY] = monotonic()


def _select(found: list[IncidentView]) -> IncidentView | None:
    """The incident chosen in the selector, the newest by default; None without any."""
    if not found:
        return None
    by_id = {incident.task_id: incident for incident in found}
    if st.session_state.get(INCIDENT_KEY) not in by_id:
        st.session_state[INCIDENT_KEY] = found[0].task_id
    chosen = st.selectbox(
        "Incident", list(by_id), key=INCIDENT_KEY, format_func=lambda task: _label(by_id[task])
    )
    return by_id[chosen]


def _label(incident: IncidentView) -> str:
    """How an incident is named in the selector."""
    return f"{incident.task_id} ({incident.state})"


def _slo_panel(name: str | None, status: BudgetStatus | None) -> None:
    """The SLO's budget remaining and burn rates, with sparklines and the burn alerts."""
    if name is None or status is None:
        st.subheader("Service level")
        st.caption("No SLO to watch yet." if name is None else f"Unknown SLO {name}.")
        return
    st.subheader(f"Service level: {status.slo}")
    samples = _sampled(status)
    columns = st.columns(1 + len(WINDOWS) + len(WINDOWS_SLOW))
    columns[0].metric(
        "Error budget remaining",
        f"{status.budget_remaining:.1%}",
        chart_data=[budget * 100 for budget, _ in samples],
        chart_type="area",
        border=True,
    )
    for column, (window, field) in zip(columns[1:], WINDOWS + WINDOWS_SLOW, strict=True):
        column.metric(
            f"Burn rate {window}",
            f"{getattr(status, field):.1f}x",
            chart_data=[burn for _, burn in samples] if window == "5m" else None,
            border=True,
        )
    if status.fast_burn:
        st.error("Fast burn: the 1h and 5m burn rates are at or above 14.4x.")
    elif status.slow_burn:
        st.warning("Slow burn: the 6h and 30m burn rates are at or above 6x.")
    else:
        st.success("No burn alert.")
    if status.hours_to_exhaustion is not None:
        st.caption(
            f"Target {status.target:.2%}; at the last hour's pace the budget lasts "
            f"{status.hours_to_exhaustion:.1f} h more."
        )


def _sampled(status: BudgetStatus) -> list[tuple[float, float]]:
    """The SLO's samples of budget remaining and 5m burn, with status added when it moved."""
    history = st.session_state.setdefault(HISTORY_KEY, {})
    samples = history.setdefault(status.slo, [])
    sample = (status.budget_remaining, status.burn_rate_5m)
    if not samples or samples[-1] != sample:
        samples.append(sample)
        del samples[:-HISTORY]
    return samples


def _autonomy_panel(view: AutonomyView) -> None:
    """The profile in force and what it lets the responder do at each risk level."""
    st.subheader(f"Autonomy: {view.profile}")
    st.dataframe(
        [{"risk": level, "outcome": outcome} for level, outcome in view.outcomes.items()],
        hide_index=True,
        width="stretch",
    )


def _incidents_panel(found: list[IncidentView]) -> None:
    """The recent incidents, newest first."""
    st.subheader("Incidents")
    if not found:
        st.caption("No incident yet.")
        return
    st.dataframe([incident.model_dump() for incident in found], hide_index=True, width="stretch")


def _timeline_panel(view: TimelineView | None) -> None:
    """The selected incident's timeline, each traced row linked to its LangSmith trace."""
    if view is None:
        st.subheader("Timeline")
        st.caption("No incident selected.")
        return
    st.subheader(f"Timeline: {view.task_id}")
    st.caption(f"State: {view.state or 'unknown'}")
    rows = [
        {
            "seq": row.seq,
            "who": row.who,
            "o que aconteceu": describe(row),
            "what": row.what,
            "trace": view.links.get(row.trace) if row.trace is not None else None,
        }
        for row in view.rows
    ]
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={"trace": st.column_config.LinkColumn("trace", display_text="open")},
    )


def _approvals_panel(pending: list[PendingView]) -> None:
    """Each request the incident waits on, answered with the buttons that name it."""
    st.subheader("Approvals")
    answer = st.session_state.get(ANSWER_KEY)
    if answer:
        st.success(answer)
    if not pending:
        st.caption("No approval pending.")
    for request in pending:
        with st.container(border=True):
            _request(request)


def _request(request: PendingView) -> None:
    """One approval request: what it asks, its risk, and its Approve and Reject buttons."""
    service = request.args.get("service", "-")
    st.markdown(
        f"**{request.capability or 'request'}** on `{service}`, proposed by "
        f"**{request.sender}** for **{request.recipient}**"
    )
    st.markdown(f"Request `{request.request_id}`")
    if request.score is not None:
        st.markdown(
            f"Risk: likelihood x severity = {request.likelihood} x {request.severity} = "
            f"{request.score} ({request.level}); outcome {request.outcome}"
        )
    approve, reject = st.columns(2)
    approve.button("Approve", key=_button_key("approve", request.request_id), type="primary")
    reject.button("Reject", key=_button_key("reject", request.request_id))
    st.session_state[SHOWN_KEY].append((request.task_id, request.request_id))


def _answer_clicked(client: InspectionClient) -> None:
    """Send the answer whose button was clicked on the last screen, before reading anew.

    Answering first lets the panels drawn after it show the incident already resumed. Only
    requests the last screen showed can be answered, each by the task it was shown on.
    """
    shown = st.session_state.get(SHOWN_KEY, [])
    st.session_state[SHOWN_KEY] = []
    for task_id, request_id in shown:
        for decision in DECISIONS:
            if st.session_state.get(_button_key(decision, request_id)):
                outcome = client.approve(task_id, request_id, decision)
                st.session_state[ANSWER_KEY] = (
                    f"{request_id} {decision}d: incident {outcome.state}"
                    if outcome is not None
                    else f"{request_id} is no longer pending."
                )


def _button_key(decision: str, request_id: str) -> str:
    """The widget key of the button answering request_id with decision."""
    return f"{decision}:{request_id}"
