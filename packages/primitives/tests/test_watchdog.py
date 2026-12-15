import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from primitives.actors import FunctionActor, HumanActor, as_node
from primitives.messages import Act, DataPart, new_message
from primitives.state import Blackboard, checkpoint_serde
from primitives.watchdog import Watchdog, WatchdogExhausted
from pytest import raises


def test_watchdog_retries_with_adaptive_backoff():
    attempts, delays = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("boom")
        return 42

    assert Watchdog(base_delay=1).run(flaky, recent_failures=1, sleep=delays.append) == 42
    assert delays == [2, 4]


def test_watchdog_raises_exhausted_with_last_error():
    delays = []

    def always():
        raise RuntimeError("boom")

    with raises(WatchdogExhausted) as info:
        Watchdog(max_attempts=2, base_delay=1).run(always, sleep=delays.append)
    assert info.value.attempts == 2
    assert isinstance(info.value.last_error, RuntimeError)
    assert delays == [1]


def test_watchdog_exhausted_becomes_error_message():
    slow = FunctionActor("slow", lambda m, c: time.sleep(1) or [])
    node = as_node(slow, gateway=None, watchdog=Watchdog(timeout_seconds=0.05, max_attempts=1))
    inbound = new_message(task_id="t", sender="caller", recipient="slow", act=Act.REQUEST)
    out = node({"task_id": "t", "inbox": [inbound], "facts": {}})
    error = out["inbox"][0]
    assert error.act is Act.ERROR
    assert error.recipient == "caller"
    assert error.parts == (DataPart(data={"error": "watchdog-exhausted", "attempts": 1}),)


def test_watchdog_does_not_retry_graph_control_flow():
    from langgraph.errors import GraphBubbleUp

    calls = []

    def bubbling():
        calls.append(1)
        raise GraphBubbleUp()

    with raises(GraphBubbleUp):
        Watchdog().run(bubbling, sleep=lambda _: None)
    assert calls == [1]


def test_watched_human_actor_interrupts_inside_graph():
    human = HumanActor("human")
    graph = StateGraph(Blackboard)
    graph.add_node("human", as_node(human, gateway=None, watchdog=Watchdog(timeout_seconds=5)))
    graph.add_edge(START, "human")
    graph.add_edge("human", END)
    app = graph.compile(checkpointer=InMemorySaver(serde=checkpoint_serde()))
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}
    ask = new_message(task_id="t", sender="agent", recipient="human", act=Act.REQUEST)
    first: dict[str, Any] = app.invoke({"task_id": "t", "inbox": [ask], "facts": {}}, config)
    assert "__interrupt__" in first
    reply = new_message(
        task_id="t",
        sender="human",
        recipient="agent",
        act=Act.RESULT,
        parts=[DataPart(data={"answer": "yes"})],
        in_reply_to=ask.id,
    )
    final = app.invoke(Command(resume=reply), config)
    assert final["inbox"][-1].sender == "human"
    assert final["facts"] == {"human.answer": "yes"}


def test_watchdog_does_not_keep_process_alive_after_timeout():
    import subprocess
    import sys
    from time import monotonic

    code = (
        "import time\n"
        "from primitives.watchdog import Watchdog, WatchdogExhausted\n"
        "try:\n"
        "    Watchdog(timeout_seconds=0.05, max_attempts=1).run(lambda: time.sleep(30))\n"
        "except WatchdogExhausted:\n"
        "    pass\n"
    )
    start = monotonic()
    subprocess.run([sys.executable, "-c", code], check=True, timeout=20)
    assert monotonic() - start < 5
