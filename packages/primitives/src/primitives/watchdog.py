from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context
from threading import Thread
from time import sleep as default_sleep

from langgraph.errors import GraphBubbleUp
from pydantic import BaseModel


class WatchdogExhausted(Exception):
    """Raised when every attempt of a watched call timed out or failed."""

    def __init__(self, attempts: int, last_error: BaseException | None) -> None:
        super().__init__(f"watchdog exhausted after {attempts} attempts: {last_error!r}")
        self.attempts = attempts
        self.last_error = last_error


class Watchdog(BaseModel):
    """Supervises a call with a per-attempt timeout and exponential backoff between retries.

    The backoff grows with the attempt number and with the caller-reported count of recent
    failures, so a degraded dependency is retried progressively less aggressively. LangGraph
    control-flow exceptions are never retried or swallowed.

    Actors holding effect capabilities must be supervised with max_attempts=1: a timed-out
    attempt is abandoned, not stopped, so an abandoned LLM loop and its retry can both
    perform effects and duplicate them.
    """

    timeout_seconds: float = 60
    max_attempts: int = 3
    base_delay: float = 0.5

    def run[T](
        self,
        fn: Callable[[], T],
        *,
        recent_failures: int = 0,
        sleep: Callable[[float], None] = default_sleep,
    ) -> T:
        """Run fn in a worker thread, retrying on timeout or error until attempts run out.

        A timed-out thread cannot be killed; it is abandoned rather than awaited.
        """
        last_error: BaseException | None = None
        for attempt in range(self.max_attempts):
            future: Future[T] = Future()
            context = copy_context()

            def target(future: Future[T] = future, context=context) -> None:
                try:
                    future.set_result(context.run(fn))
                except Exception as error:
                    future.set_exception(error)

            Thread(target=target, daemon=True).start()
            try:
                return future.result(timeout=self.timeout_seconds)
            except GraphBubbleUp:
                raise
            except Exception as error:
                last_error = error
            if attempt + 1 < self.max_attempts:
                sleep(self.base_delay * 2 ** (attempt + recent_failures))
        raise WatchdogExhausted(self.max_attempts, last_error)
