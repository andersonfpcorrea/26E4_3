"""The visualizer's Streamlit entry point: `streamlit run apps/visualizer/src/visualizer/app.py`.

Offline (`make viz-offline`) it plays the bad-deploy scenario in process, one OfflineSession
per browser session. Remote (`make viz API_URL=...`) it reads the deployed API with the
operator's AWS identity; the signed client is a cached resource, kept out of the session
state, and building it never stores the keys anywhere.
"""

from os import environ

import streamlit as st
from streamlit.components.v1 import iframe

from visualizer.dashboard import configure_page, render
from visualizer.offline import OfflineSession
from visualizer.remote import remote_client
from visualizer.settings import Settings, settings_from

OFFLINE_KEY = "viz_offline"
ROOM_ENV = "VIZ_ROOM_URL"
ROOM_HEIGHT = 1400
ROOM_STYLE = (
    "<style>header[data-testid='stHeader']{display:none}"
    ".block-container{padding:0 !important;max-width:100% !important}"
    "iframe{border:0}</style>"
)


@st.cache_resource(show_spinner=False)
def _remote(url: str, region: str | None):
    """The signed client of the API at url, built once per URL and region."""
    return remote_client(url, region=region)


def _offline(settings: Settings) -> None:
    """The screen over this browser session's offline scenario."""
    session = st.session_state.get(OFFLINE_KEY)
    if session is None:
        session = OfflineSession()
        st.session_state[OFFLINE_KEY] = session
    render(
        session.client,
        slo=session.slo,
        refresh=settings.refresh,
        source="offline (bad-deploy scenario, scripted models, in process)",
        stepper=session,
        autoplay=settings.autoplay,
    )


def _remote_screen(settings: Settings) -> None:
    """The screen over the deployed API, or what is missing to reach it."""
    if settings.api_url is None:
        st.error("Remote mode needs API_URL: the api Function URL (stack output ApiUrl).")
        return
    try:
        client = _remote(settings.api_url, settings.region)
    except ValueError as error:
        st.error(str(error))
        return
    render(
        client,
        slo=settings.slo,
        refresh=settings.refresh,
        source=f"remote ({settings.api_url})",
    )


def _room(url: str) -> None:
    """The incident room page (visualizer.live) full width inside this Streamlit app."""
    st.markdown(ROOM_STYLE, unsafe_allow_html=True)
    iframe(url, height=ROOM_HEIGHT, scrolling=True)


def main() -> None:
    """Draw the screen the environment selects; VIZ_ROOM_URL shows the incident room."""
    configure_page()
    room = environ.get(ROOM_ENV)
    if room:
        _room(room)
        return
    settings = settings_from(environ)
    if settings.mode == "remote":
        _remote_screen(settings)
    else:
        _offline(settings)


main()
