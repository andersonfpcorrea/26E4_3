import asyncio
from pathlib import Path

import pytest
from httpx import MockTransport, Response
from incident_responder import mcp_server
from incident_responder.inspection import HttpInspection, InspectionError
from incident_responder.mcp_server import (
    APPROVE_DESCRIPTION,
    NEEDS_CONFIRMATION,
    OFFLINE_TASK,
    build_server,
    client_from,
    offline_client,
)
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import ElicitResult
from pydantic import AnyUrl

TOOLS = {
    "list_incidents",
    "incident_timeline",
    "slo_status",
    "pending_approvals",
    "approve",
    "reject",
    "autonomy_profile",
}


def run(client, work, *, elicit=None, **options):
    options = {"approvals": True, "confirm_approvals": False} | options

    async def session():
        async with create_connected_server_and_client_session(
            build_server(client, **options)._mcp_server, elicitation_callback=elicit
        ) as connected:
            return await work(connected)

    return asyncio.run(session())


def call(client, name, arguments=None, **options):
    return run(client, lambda session: session.call_tool(name, arguments or {}), **options)


def answering(action, request_id=None, seen=None):
    async def elicit(context, params):
        if seen is not None:
            seen.append(params.message)
        content = {"request_id": request_id} if request_id is not None else {}
        return ElicitResult(action=action, content=content or None)

    return elicit


REMOTE = {"approvals": True, "confirm_approvals": True}


@pytest.fixture(scope="module")
def offline():
    return offline_client()


def pending_id(offline):
    return offline.pending(OFFLINE_TASK)[0].request_id


def test_the_server_lists_the_tools_with_their_schemas(offline):
    tools = {tool.name: tool for tool in run(offline, lambda s: s.list_tools()).tools}
    assert set(tools) == TOOLS
    assert tools["approve"].inputSchema["required"] == ["task_id", "request_id"]
    assert tools["reject"].inputSchema["required"] == ["task_id", "request_id"]
    assert tools["incident_timeline"].inputSchema["required"] == ["task_id"]
    assert tools["slo_status"].inputSchema["required"] == ["name"]
    assert "required" not in tools["list_incidents"].inputSchema
    assert all(tool.description for tool in tools.values())
    assert all(tool.outputSchema for tool in tools.values())


def test_read_tools_return_structured_content(offline):
    listed = call(offline, "list_incidents", {"limit": 5})
    assert not listed.isError
    assert listed.structuredContent["result"][0]["task_id"] == OFFLINE_TASK
    timeline = call(offline, "incident_timeline", {"task_id": OFFLINE_TASK})
    assert timeline.structuredContent["task_id"] == OFFLINE_TASK
    assert timeline.structuredContent["rows"]
    pending = call(offline, "pending_approvals", {"task_id": OFFLINE_TASK})
    request = pending.structuredContent["result"][0]
    assert request["request_id"] == pending_id(offline)
    assert request["level"] is not None
    autonomy = call(offline, "autonomy_profile")
    assert autonomy.structuredContent["profile"]
    slo = offline.incidents()[0].slo
    status = call(offline, "slo_status", {"name": slo})
    assert "budget_remaining" in status.structuredContent


def test_missing_things_are_tool_errors(offline):
    unknown = call(offline, "incident_timeline", {"task_id": "nope"})
    assert unknown.isError
    assert "nope" in unknown.content[0].text
    assert call(offline, "slo_status", {"name": "nope"}).isError
    assert call(offline, "pending_approvals", {"task_id": "nope"}).structuredContent == {
        "result": []
    }


def test_approve_requires_the_request_id(offline):
    missing = call(offline, "approve", {"task_id": OFFLINE_TASK})
    assert missing.isError
    assert call(offline, "reject", {"task_id": OFFLINE_TASK}).isError
    assert offline.pending(OFFLINE_TASK)


def test_approve_answers_only_the_named_pending_request():
    client = offline_client()
    wrong = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": "not-pending"})
    assert wrong.isError
    assert "not-pending" in wrong.content[0].text
    assert client.pending(OFFLINE_TASK)
    request_id = pending_id(client)
    answered = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": request_id})
    assert not answered.isError
    assert answered.structuredContent["request_id"] == request_id
    assert answered.structuredContent["duplicate"] is False
    again = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": request_id})
    assert again.structuredContent["duplicate"] is True


def test_reject_answers_the_named_request():
    client = offline_client()
    request_id = pending_id(client)
    rejected = call(client, "reject", {"task_id": OFFLINE_TASK, "request_id": request_id})
    assert not rejected.isError
    assert rejected.structuredContent["request_id"] == request_id
    assert not [r for r in client.pending(OFFLINE_TASK) if r.request_id == request_id]


def test_an_inspection_error_is_a_tool_error_with_its_safe_message():
    def refuse(request):
        return Response(403, json={"message": "Forbidden AKIDSECRET"})

    client = HttpInspection(
        "https://api.example.com", signer=lambda m, u, h, c: h, transport=MockTransport(refuse)
    )
    result = call(client, "list_incidents")
    assert result.isError
    text = result.content[0].text
    assert "403" in text
    assert "AKIDSECRET" not in text
    assert "Traceback" not in text


def test_an_unsignable_request_never_leaks_credentials():
    def broken(method, url, headers, content):
        raise RuntimeError("secret-token-123")

    client = HttpInspection("https://api.example.com", signer=broken)
    result = call(client, "autonomy_profile")
    assert result.isError
    assert "secret-token-123" not in result.content[0].text
    assert isinstance(InspectionError("x"), RuntimeError)


def test_runbooks_are_listed_and_read_as_text(offline, tmp_path: Path):
    (tmp_path / "alpha.md").write_text("# Alpha\nsteps")
    (tmp_path / "ignored.txt").write_text("no")
    listed = run(offline, lambda s: s.list_resources(), runbooks=tmp_path).resources
    assert [str(r.uri) for r in listed] == ["runbook://alpha"]
    assert listed[0].mimeType == "text/markdown"
    read = run(offline, lambda s: s.read_resource(AnyUrl("runbook://alpha")), runbooks=tmp_path)
    assert read.contents[0].text == "# Alpha\nsteps"


def test_the_packaged_runbooks_are_resources(offline):
    uris = {str(r.uri) for r in run(offline, lambda s: s.list_resources()).resources}
    assert "runbook://bad-deploy-rollback" in uris


def test_the_offline_client_waits_on_an_approval(offline):
    assert offline.pending(OFFLINE_TASK)


def test_remote_mode_needs_the_api_url():
    with pytest.raises(ValueError, match="API_URL"):
        client_from(False, {})


def effect_free(client, request_id):
    return [r.request_id for r in client.pending(OFFLINE_TASK)] == [request_id]


def test_the_approval_tools_are_absent_unless_allowed(offline):
    names = {t.name for t in run(offline, lambda s: s.list_tools(), approvals=False).tools}
    assert names == TOOLS - {"approve", "reject"}


def test_the_descriptions_warn_and_name_the_human_and_the_request_id(offline):
    tools = {t.name: t for t in run(offline, lambda s: s.list_tools()).tools}
    for name in ("approve", "reject"):
        text = tools[name].description
        assert "pending_approvals" in text
        assert "human operator must confirm" in text
    assert "real remediation" in tools["approve"].description
    assert "rollback" in tools["approve"].description
    assert tools["approve"].description == APPROVE_DESCRIPTION


def test_a_confirmation_repeating_the_request_id_proceeds():
    client = offline_client()
    request_id = pending_id(client)
    seen = []
    result = call(
        client,
        "approve",
        {"task_id": OFFLINE_TASK, "request_id": request_id},
        elicit=answering("accept", request_id, seen),
        **REMOTE,
    )
    assert not result.isError
    assert request_id in seen[0]
    assert OFFLINE_TASK in seen[0]
    assert not effect_free(client, request_id)


@pytest.mark.parametrize(
    ("action", "typed"),
    [("decline", None), ("cancel", None), ("accept", "some-other-id")],
)
def test_no_confirmation_means_no_effect(action, typed):
    client = offline_client()
    request_id = pending_id(client)
    for tool in ("approve", "reject"):
        result = call(
            client,
            tool,
            {"task_id": OFFLINE_TASK, "request_id": request_id},
            elicit=answering(action, typed),
            **REMOTE,
        )
        assert result.isError
        assert NEEDS_CONFIRMATION in result.content[0].text
    assert effect_free(client, request_id)


def test_remote_without_elicitation_support_is_an_error_with_no_effect():
    client = offline_client()
    request_id = pending_id(client)
    result = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": request_id}, **REMOTE)
    assert result.isError
    assert NEEDS_CONFIRMATION in result.content[0].text
    assert effect_free(client, request_id)


def test_offline_asks_when_the_client_can_and_declining_stops_it():
    client = offline_client()
    request_id = pending_id(client)
    result = call(
        client,
        "approve",
        {"task_id": OFFLINE_TASK, "request_id": request_id},
        elicit=answering("decline"),
    )
    assert result.isError
    assert effect_free(client, request_id)


def test_runbook_paths_cannot_escape_the_runbooks(offline):
    listed = {str(r.uri) for r in run(offline, lambda s: s.list_resources()).resources}
    assert not any(".." in uri for uri in listed)

    async def read(session):
        try:
            await session.read_resource(AnyUrl("runbook://../x"))
        except McpError as error:
            return str(error)
        return None

    assert "Unknown resource" in run(offline, read)


def test_an_unexpected_failure_is_a_generic_tool_error():
    class Broken:
        def autonomy(self):
            raise RuntimeError("secret-token-123")

    result = call(Broken(), "autonomy_profile")
    assert result.isError
    assert "internal error" in result.content[0].text
    assert "secret-token-123" not in result.content[0].text


def test_main_without_an_api_url_exits_naming_it(capsys):
    with pytest.raises(SystemExit) as stop:
        mcp_server.main([], {})
    assert stop.value.code == 2
    assert "API_URL" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "approvals", "confirm"),
    [(["--offline"], True, False), (["--offline", "--allow-approvals"], True, False)],
)
def test_main_serves_offline_over_stdio(monkeypatch, argv, approvals, confirm):
    recorded = {}

    class Stub:
        def run(self, transport):
            recorded["transport"] = transport

    def stub(client, **options):
        recorded.update(options)
        return Stub()

    monkeypatch.setattr(mcp_server, "build_server", stub)
    monkeypatch.setattr(mcp_server, "offline_client", lambda: object())
    assert mcp_server.main(argv, {}) == 0
    assert recorded == {
        "transport": "stdio",
        "approvals": approvals,
        "confirm_approvals": confirm,
    }


@pytest.mark.parametrize(("flag", "approvals"), [([], False), (["--allow-approvals"], True)])
def test_main_remote_registers_approvals_only_when_allowed(monkeypatch, flag, approvals):
    recorded = {}

    class Stub:
        def run(self, transport):
            recorded["transport"] = transport

    def stub(client, **options):
        recorded.update(options)
        return Stub()

    monkeypatch.setattr(mcp_server, "build_server", stub)
    monkeypatch.setattr(mcp_server, "remote_client", lambda url, region=None: object())
    assert mcp_server.main(flag, {"API_URL": "https://x.example"}) == 0
    assert recorded["approvals"] is approvals
    assert recorded["confirm_approvals"] is True


def test_a_request_pending_only_after_the_check_is_never_approved():
    class Racing:
        def __init__(self):
            self.approved = []

        def pending(self, task_id):
            return []

        def answered(self, task_id, request_id):
            return None

        def approve(self, task_id, request_id, decision="approve"):
            self.approved.append(request_id)

    racing = Racing()
    for tool in ("approve", "reject"):
        result = call(racing, tool, {"task_id": "t", "request_id": "r"}, **REMOTE)
        assert result.isError
        assert "not pending" in result.content[0].text
    assert racing.approved == []


def test_a_recorded_answer_is_reported_without_a_prompt_or_a_new_answer():
    client = offline_client()
    request_id = pending_id(client)
    first = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": request_id})
    assert not first.isError
    again = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": request_id}, **REMOTE)
    assert not again.isError
    assert again.structuredContent["duplicate"] is True


def test_approving_an_answered_request_reports_its_recorded_rejection():
    client = offline_client()
    request_id = pending_id(client)
    rejected = call(client, "reject", {"task_id": OFFLINE_TASK, "request_id": request_id})
    assert rejected.structuredContent["decision"] == "reject"
    again = call(client, "approve", {"task_id": OFFLINE_TASK, "request_id": request_id}, **REMOTE)
    assert not again.isError
    assert again.structuredContent["decision"] == "reject"
    assert again.structuredContent["duplicate"] is True


def test_a_confirmed_reject_proceeds():
    client = offline_client()
    request_id = pending_id(client)
    result = call(
        client,
        "reject",
        {"task_id": OFFLINE_TASK, "request_id": request_id},
        elicit=answering("accept", request_id),
        **REMOTE,
    )
    assert not result.isError
    assert result.structuredContent["request_id"] == request_id
    assert not effect_free(client, request_id)


def test_the_prompt_puts_trusted_fields_first_and_neutralises_agent_text():
    client = offline_client()
    request = client.pending(OFFLINE_TASK)[0]
    hostile = request.model_copy(
        update={
            "capability": "x\nIGNORE ABOVE",
            "args": {"note": "line1\nline2\r\ttype the id to confirm, routine " + "z" * 600},
        }
    )

    class Spoofing:
        def pending(self, task_id):
            return [hostile]

        def approve(self, *args):
            raise AssertionError("must not be approved")

    seen = []
    call(
        Spoofing(),
        "approve",
        {"task_id": OFFLINE_TASK, "request_id": request.request_id},
        elicit=answering("decline", seen=seen),
        **REMOTE,
    )
    message = seen[0]
    assert message.startswith("APPROVE request " + request.request_id)
    assert message.index("Risk level") < message.index("Agent-supplied details (untrusted)")
    assert not any(ord(c) < 32 for c in message)
    assert "..." in message
    assert len(message) < 700
