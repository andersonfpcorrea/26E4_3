"""The responder's current autonomy profile, changeable at runtime by operators."""

from threading import Lock

from primitives.policy import PROFILES, AutonomyProfile

ORDER: tuple[str, ...] = ("cautious", "balanced", "bold")


def _checked(name: str) -> str:
    if name not in ORDER:
        raise ValueError(f"unknown autonomy profile: {name}")
    return name


class AutonomyState:
    """Which autonomy profile the gateway applies now, ordered cautious < balanced < bold.

    The gateway reads `current` on every decision, so a change takes effect on the next
    proposed action. Unknown profile names raise ValueError.
    """

    def __init__(self, profile: str) -> None:
        """Start with the named profile."""
        self._lock = Lock()
        self._name = _checked(profile)

    def current(self) -> AutonomyProfile:
        """Return the profile in force."""
        with self._lock:
            return PROFILES[self._name]

    def set(self, name: str) -> None:
        """Switch to the named profile from now on."""
        self.swap(name)

    def swap(self, name: str) -> str:
        """Switch to the named profile atomically and return the previous profile's name."""
        checked = _checked(name)
        with self._lock:
            previous, self._name = self._name, checked
            return previous

    def lower(self, name: str) -> str | None:
        """Switch to name only if it grants no more freedom; return the previous name.

        A raise is skipped and None is returned, leaving the profile unchanged. The check
        and the switch happen under one lock, so a concurrent change cannot turn an
        accepted lowering into a raise.
        """
        checked = _checked(name)
        with self._lock:
            if ORDER.index(checked) > ORDER.index(self._name):
                return None
            previous, self._name = self._name, checked
            return previous

    def is_raise(self, name: str) -> bool:
        """Tell whether switching to name would grant more freedom than the current profile."""
        checked = _checked(name)
        with self._lock:
            return ORDER.index(checked) > ORDER.index(self._name)
