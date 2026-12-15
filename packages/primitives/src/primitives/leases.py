from typing import Protocol


class LeaseStore(Protocol):
    """Time-bounded exclusive claim on a task, so only one worker drives it at a time."""

    def acquire(self, task_id: str, holder: str, ttl_seconds: float, now: float) -> bool:
        """Claim the task for holder until now + ttl_seconds.

        Succeeds when the task is unclaimed, its lease has expired, or holder already
        owns it. Returns False while another holder's lease is live.
        """
        ...

    def release(self, task_id: str, holder: str) -> None:
        """Give up the lease; a no-op when holder is not the current holder."""
        ...
