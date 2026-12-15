"""The bad-deploy incident played in process, one step at a time, for the offline visualizer.

The whole responder runs in memory over the simulated orders service with scripted models,
exactly as the offline demo does, but the clock starts before the bad build ships and moves
forward one step per advance, so the error budget can be watched burning down before the
alarm fires. The step at the alarm submits it: the investigation runs and stops at the
approval it needs, which a human answers through the client like on the deployed API.
"""

from incident_responder.config import AppConfig, load_app_config, load_slos
from incident_responder.inspection import LocalInspection
from incident_responder.offline import (
    CONFIG_ROOT,
    KNOWLEDGE_ROOT,
    alarm_message,
    offline_system,
)
from incident_responder.scenarios import SCENARIOS

LEAD_MINUTES = 60
STEP_MINUTES = 10
SLO_PROFILE = "production"


class _Clock:
    """The simulated time, moved only by the session."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class OfflineSession:
    """One offline incident under the app config, alarm due lead_minutes after it starts.

    client inspects and answers it; slo names the alarming SLO; advance moves the clock
    step_minutes on until the alarm is due, then raises the alarm once, and does nothing
    after that; stage says where the scenario is.
    """

    def __init__(
        self,
        scenario: str = "bad-deploy",
        *,
        config: AppConfig | None = None,
        lead_minutes: int = LEAD_MINUTES,
        step_minutes: int = STEP_MINUTES,
    ) -> None:
        """Build the responder over scenario with the clock lead_minutes before its alarm."""
        self._scenario = SCENARIOS[scenario]
        self._step = step_minutes * 60
        self._clock = _Clock(self._scenario.alarm_at - lead_minutes * 60)
        self._task_id = f"offline-{scenario}"
        self.alarmed = False
        settings = config or load_app_config(CONFIG_ROOT / "app.yaml")
        system, _ = offline_system(
            scenario,
            settings,
            slos=load_slos(CONFIG_ROOT / "slos.yaml", SLO_PROFILE),
            knowledge_root=KNOWLEDGE_ROOT,
            clock=self._clock,
        )
        self._system = system
        self.client = LocalInspection(system)
        self.knowledge = system.knowledge

    @property
    def slo(self) -> str:
        """The SLO whose alarm opens the incident."""
        return self._scenario.alarm_slo

    @property
    def stage(self) -> str:
        """Minutes left before the alarm, or the incident's state once it is raised."""
        if not self.alarmed:
            minutes = (self._scenario.alarm_at - self._clock.now) / 60
            return f"{minutes:.0f} min before the {self.slo} alarm"
        return f"incident {self._task_id}: {self._system.runtime.state(self._task_id).value}"

    def advance(self) -> None:
        """Move one step: time towards the alarm, then the alarm itself, then nothing."""
        if self.alarmed:
            return
        if self._clock.now < self._scenario.alarm_at:
            self._clock.now = min(self._clock.now + self._step, self._scenario.alarm_at)
            return
        self.alarmed = True
        self._system.runtime.submit(alarm_message(self._scenario, self._task_id))
