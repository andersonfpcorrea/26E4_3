from incident_responder.timeline import Row
from visualizer.room import activity, outcome, stages


def _row(seq: int, kind: str, who: str, what: str) -> Row:
    return Row(seq=seq, kind=kind, who=who, what=what)


OPENING = [
    _row(1, "message", "cloudwatch", "cloudwatch -> incident request"),
    _row(2, "state", "runtime", "state working"),
    _row(3, "query", "metrics-analyst", "metrics-analyst query query_metrics"),
    _row(4, "message", "commander", "commander -> investigation delegate"),
    _row(5, "message", "metrics-analyst", "metrics-analyst -> analysts result"),
    _row(6, "message", "events-analyst", "events-analyst -> analysts error"),
    _row(7, "message", "skeptic", "skeptic -> scrutiny result"),
    _row(8, "message", "decision", "decision -> commander result"),
    _row(9, "policy", "gateway", "policy rollback require-approval (B/3=6 medium)"),
    _row(10, "message", "remediator", "remediator -> on-call request"),
]
APPROVED = [
    _row(11, "state", "runtime", "state input-required"),
    _row(12, "message", "on-call", "on-call -> remediator approve"),
    _row(13, "effect", "remediator", "effect rollback intent"),
]
CLOSING = [
    _row(15, "message", "monitor", "monitor -> commander result"),
    _row(16, "message", "reporter", "reporter -> incident result"),
    _row(17, "effect", "reporter", "effect ingest_document ok"),
    _row(18, "state", "runtime", "state completed"),
]


def _ended(step: str) -> list[Row]:
    return [
        *OPENING,
        *APPROVED,
        _row(14, "effect", "remediator", f"effect rollback {step}"),
        *CLOSING,
    ]


def test_a_successful_action_resolves_the_incident() -> None:
    said = outcome(_ended("ok"), "completed", 0)
    assert said["tone"] == "resolved"
    assert said["title"] == "Resolved"
    assert "rollback" in said["detail"]


def test_a_failed_action_escalates_with_the_reason() -> None:
    said = outcome(_ended("error"), "completed", 0)
    assert said["tone"] == "escalated"
    assert said["title"] == "Escalated to on-call"
    assert said["detail"].startswith("rollback failed to execute")
    status = {stage["key"]: stage["status"] for stage in stages(_ended("error"), "completed", 0)}
    assert status["act"] == "failed"
    assert status["verify"] == "skipped"
    assert status["approve"] == "done"


def test_no_action_escalates() -> None:
    rows = [*OPENING[:8], _row(18, "state", "runtime", "state completed")]
    said = outcome(rows, "completed", 0)
    assert said["tone"] == "escalated"
    assert "no safe action" in said["detail"]


def test_a_pending_approval_is_the_headline() -> None:
    said = outcome(OPENING, "input-required", 1)
    assert said["title"] == "Waiting for your approval"
    assert "rollback (risk 6, medium)" in said["detail"]
    status = {stage["key"]: stage["status"] for stage in stages(OPENING, "input-required", 1)}
    assert status["approve"] == "active"


def test_activity_tells_the_story_without_plumbing() -> None:
    told = [event["text"] for event in activity(_ended("ok"))]
    assert told[0] == "CloudWatch alarm fired: checkout fast burn, incident opened"
    assert "Commander delegated the investigation to 3 analysts" in told
    assert "Metrics analyst reported findings, using query_metrics" in told
    assert "Commander decided the action: rollback" in told
    assert "Policy gateway: rollback is medium risk (score 6), needs human approval" in told
    assert "On-call approved the action" in told
    assert "Remediator executed rollback" in told
    assert told[-1] == "Incident closed"
    assert not any("intent" in text or "->" in text for text in told)


def test_repeated_events_are_counted_once() -> None:
    rows = [*OPENING, _row(20, "message", "metrics-analyst", "metrics-analyst -> analysts result")]
    found = [
        event for event in activity(rows) if event["text"].startswith("Metrics analyst reported")
    ]
    assert len(found) == 1
    assert found[0]["times"] == 2


def test_live_tool_calls_show_who_called_what() -> None:
    rows = [*OPENING, _row(21, "query", "skeptic", "skeptic query list_deploys")]
    told = {event["text"]: event["stage"] for event in activity(rows)}
    assert told["Skeptic called list_deploys"] == "debate"


def test_a_message_payload_is_told_as_the_agent_s_reasoning() -> None:
    from visualizer.room import thought

    claims = {
        "parts": [
            {
                "kind": "data",
                "data": {
                    "claims": [
                        {
                            "cause": "bad-deploy",
                            "confidence": 0.7,
                            "hypothesis": "v42 deployed before onset",
                        }
                    ]
                },
            }
        ]
    }
    assert thought(claims) == "bad-deploy (confidence 0.7): v42 deployed before onset"
    verdicts = {
        "parts": [
            {
                "kind": "data",
                "data": {
                    "verdicts": [
                        {"index": 1, "verdict": "refuted", "evidence": ["no deploy of v42"]}
                    ]
                },
            }
        ]
    }
    assert thought(verdicts) == "claim 1 refuted: no deploy of v42"
    decided = {"parts": [{"kind": "text", "text": "Decided cause bad-deploy (score 1.00)"}]}
    assert thought(decided) == "Decided cause bad-deploy (score 1.00)"
    acted = {"parts": [{"kind": "data", "data": {"action": "rollback", "rationale": "runbook"}}]}
    assert thought(acted) == "rollback: runbook"
    assert thought({"parts": []}) is None
