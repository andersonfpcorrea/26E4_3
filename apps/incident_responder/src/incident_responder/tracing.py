"""LangSmith tracing of incident runs, kept behind one switch and never on by default.

Tracing is off unless LANGSMITH_TRACING is true. When it is on, every run of a task is one
LangSmith trace, so the LangGraph steps nest under it, and the trace id current at the
moment an entry is appended is stamped on that Ledger entry, so a timeline row can link to
the full LLM trace. Links are built without any key: from the project's own URL, copied
from the LangSmith UI at deploy time, or, failing that, from the project name.
"""

from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from logging import getLogger
from urllib.parse import quote

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith.run_helpers import get_current_run_tree, trace, tracing_context
from langsmith.utils import get_env_var

TRACING_ENV = "LANGSMITH_TRACING"
KEY_ENV = "LANGSMITH_API_KEY"
PROJECT_ENV = "LANGSMITH_PROJECT"
PROJECT_URL_ENV = "LANGSMITH_PROJECT_URL"
SECRET_ARN_ENV = "LANGSMITH_SECRET_ARN"
BACKGROUND_ENV = "LANGCHAIN_CALLBACKS_BACKGROUND"
DEFAULT_BASE = "https://smith.langchain.com"
UNSET_SECRET = "unset"

_log = getLogger(__name__)


def tracing_enabled(environ: Mapping[str, str]) -> bool:
    """Whether environ switches LangSmith tracing on (LANGSMITH_TRACING set to true)."""
    return environ.get(TRACING_ENV, "").strip().lower() == "true"


def langsmith_trace_id() -> str | None:
    """The id of the LangSmith trace the caller runs inside, or None outside any trace."""
    run = get_current_run_tree()
    return str(run.trace_id) if run is not None else None


def trace_url(
    project: str | None,
    trace_id: str,
    *,
    project_url: str | None = None,
    base: str = DEFAULT_BASE,
) -> str:
    """The LangSmith link to a trace, built without a key.

    With project_url, the project's page as the LangSmith UI shows it (it carries the
    organisation and project ids), the link is `{project_url}/r/{trace_id}`. Otherwise it
    is built from the project name under base; that name-based form is unverified against
    LangSmith's routing, which addresses projects by id, so a deployment should pass
    project_url.
    """
    escaped = quote(trace_id, safe="")
    if project_url:
        return f"{project_url.rstrip('/')}/r/{escaped}"
    return f"{base.rstrip('/')}/projects/p/{quote(project or '', safe='')}/r/{escaped}"


def configure_tracing(
    env: Mapping[str, str],
    read_secret: Callable[[str, str], str],
    region: str,
    *,
    target: MutableMapping[str, str],
) -> bool:
    """Prepare LangSmith for this process and report whether runs will be traced.

    Only when env enables tracing, the key is read from the secret LANGSMITH_SECRET_ARN
    names and placed in target as LANGSMITH_API_KEY, never logged, LANGCHAIN_CALLBACKS_BACKGROUND
    is set to false so callbacks run before a run returns rather than on a thread a frozen
    Lambda container would strand, and LangSmith's cached environment reads are cleared so a
    client built later sees it. A missing ARN, an
    unreadable secret or the unset placeholder leaves tracing off with a warning that names
    the cause but not the value, and sets LANGSMITH_TRACING to false in target so LangChain's
    own env-driven tracing is off too, since an incident must not fail for want of a trace.
    """
    if not tracing_enabled(env):
        return False
    key = _read_key(env, read_secret, region)
    if key is None:
        target[TRACING_ENV] = "false"
        return False
    target[KEY_ENV] = key
    target[BACKGROUND_ENV] = "false"
    _clear_cached_env()
    return True


def _clear_cached_env() -> None:
    """Drop LangSmith's cached environment reads so the key just set is seen."""
    clear = getattr(get_env_var, "cache_clear", None)
    if clear is not None:
        clear()


def _read_key(
    env: Mapping[str, str], read_secret: Callable[[str, str], str], region: str
) -> str | None:
    """The LangSmith key the configured secret holds, or None, logging why not without values."""
    arn = env.get(SECRET_ARN_ENV)
    if not arn:
        _log.warning("tracing disabled: %s is not set", SECRET_ARN_ENV)
        return None
    try:
        key = read_secret(arn, region).strip()
    except Exception as error:
        _log.warning("tracing disabled: secret not read (%s)", type(error).__name__)
        return None
    if not key or key == UNSET_SECRET:
        _log.warning("tracing disabled: the LangSmith secret holds no key")
        return None
    return key


@contextmanager
def traced_run(
    task_id: str,
    composition: str,
    *,
    enabled: bool,
    flush: Callable[[], None] = wait_for_all_tracers,
) -> Iterator[None]:
    """Run the block as one LangSmith trace of the task, or plainly when tracing is off.

    The trace carries task_id and composition as metadata. Once the trace has closed, even
    when the block raised, flush is called so every pending run is sent before the caller
    returns: a Lambda container is frozen between invocations and would otherwise strand
    them. A failed flush is logged by its error type and never fails the run. Nothing from
    LangSmith is entered, touched or flushed when enabled is false. Only runtime runs are
    traced: the Worker's routing and control records (joined:, SLO claims, operator commands
    and autonomy changes) happen outside any trace and are left unstamped, as are the /slo
    routes.
    """
    if not enabled:
        yield
        return
    try:
        with (
            tracing_context(enabled=True),
            trace(
                "incident-run",
                "chain",
                metadata={"task_id": task_id, "composition": composition},
            ),
        ):
            yield
    finally:
        _flush(flush)


def _flush(flush: Callable[[], None]) -> None:
    """Call flush, logging a failure by its type only, since its message may carry a key."""
    try:
        flush()
    except Exception as error:
        _log.warning("traces not flushed: %s", type(error).__name__)
