"""What the visualizer connects to, read from the environment the Makefile targets set.

VIZ_MODE is offline (the default: the bad-deploy scenario in process) or remote (the
deployed API at API_URL, signed with the default AWS session; AWS_REGION picks the signing
region). VIZ_REFRESH is the refresh period in seconds, 0 for none; VIZ_SLO the SLO to watch
in remote mode; VIZ_AUTOPLAY=1 starts the offline scenario playing a step per refresh.
"""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, Field

MODE_ENV = "VIZ_MODE"
API_URL_ENV = "API_URL"
REGION_ENV = "AWS_REGION"
REFRESH_ENV = "VIZ_REFRESH"
SLO_ENV = "VIZ_SLO"
AUTOPLAY_ENV = "VIZ_AUTOPLAY"
DEFAULT_REFRESH = 5.0
TRUE = ("1", "true", "yes", "on")


class Settings(BaseModel, frozen=True):
    """How the visualizer is connected and how often it refreshes."""

    mode: Literal["offline", "remote"] = "offline"
    api_url: str | None = None
    region: str | None = None
    refresh: float | None = Field(default=DEFAULT_REFRESH, gt=0)
    slo: str | None = None
    autoplay: bool = False


def settings_from(env: Mapping[str, str]) -> Settings:
    """The settings env names; ValueError for an unknown mode or a malformed refresh."""
    refresh = float(env.get(REFRESH_ENV) or DEFAULT_REFRESH)
    return Settings(
        mode=env.get(MODE_ENV) or "offline",
        api_url=env.get(API_URL_ENV) or None,
        region=env.get(REGION_ENV) or None,
        refresh=refresh if refresh > 0 else None,
        slo=env.get(SLO_ENV) or None,
        autoplay=(env.get(AUTOPLAY_ENV) or "").lower() in TRUE,
    )
