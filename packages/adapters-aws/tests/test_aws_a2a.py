from json import loads

import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, Part
from a2a.types import DataPart as A2ADataPart
from a2a.types import TextPart as A2ATextPart
from a2a.utils import new_task
from botocore.credentials import Credentials
from httpx import Client, ConnectError, MockTransport, Response
from primitives.actors import ActorContext
from primitives.capabilities import CapabilityRegistry, EffectProfile, Mode, Reach, capability
from primitives.messages import Act, DataPart, TextPart, data_of, new_message
from primitives_aws.a2a import (
    MAX_INPUT_CHARACTERS,
    MAX_REPLY_BYTES,
    MAX_REPORTED,
    RemoteActor,
    sigv4_signer,
    trace_entry,
    unsigned,
)
from pydantic import BaseModel
from starlette.testclient import TestClient

URL = "http://testserver/"


class Empty(BaseModel):
    pass


@capability(name="look", description="read", mode=Mode.QUERY)
def look(request: Empty) -> dict:
    return {}


@capability(
    name="push",
    description="change",
    mode=Mode.EFFECT,
    effect=EffectProfile(severity=2, reach=Reach.SINGLE, reversible=True),
)
def push(request: Empty) -> dict:
    return {}


REGISTRY = CapabilityRegistry([look, push])


class EchoExecutor(AgentExecutor):
    """Answers a DataPart artifact describing the parts it received, or fails on demand."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task(context.message)
        await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        texts = [p.root.text for p in context.message.parts if isinstance(p.root, A2ATextPart)]
        data = [p.root.data for p in context.message.parts if isinstance(p.root, A2ADataPart)]
        for item in data:
            if "trace" in item:
                await updater.add_artifact(
                    [Part(root=A2ADataPart(data={"calls": item["trace"]}))], name="trace"
                )
        if any(d.get("fail") for d in data):
            await updater.failed(
                message=updater.new_agent_message(
                    parts=[Part(root=A2ADataPart(data={"error": "invalid-claims"}))]
                )
            )
            return
        await updater.add_artifact(
            [
                Part(root=A2ATextPart(text="echo")),
                Part(root=A2ADataPart(data={"texts": texts, "data": data})),
            ],
            name="answer",
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError


def echo_app():
    card = AgentCard(
        name="echo",
        description="echo",
        url=URL,
        version="1",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text"],
        default_output_modes=["text"],
        skills=[],
    )
    handler = DefaultRequestHandler(agent_executor=EchoExecutor(), task_store=InMemoryTaskStore())
    return A2AStarletteApplication(agent_card=card, http_handler=handler).build()


def request(*parts):
    return new_message(
        task_id="inc-1",
        sender="commander",
        recipient="events-analyst",
        act=Act.REQUEST,
        parts=parts,
    )


def context():
    return ActorContext(task_id="inc-1", facts={}, actor="events-analyst")


def mock_client(handler):
    return Client(transport=MockTransport(handler))


def test_round_trip_maps_the_task_message_and_the_reply_parts():
    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=TestClient(echo_app()))
    inbound = request(TextPart(text="investigate"), DataPart(data={"slo": "checkout"}))
    [reply] = actor.handle(inbound, context())
    assert reply.act is Act.RESULT
    assert (reply.sender, reply.recipient, reply.task_id) == (
        "events-analyst",
        "commander",
        "inc-1",
    )
    assert reply.in_reply_to == inbound.id and reply.causal_parent == inbound.id
    assert reply.parts[0] == TextPart(text="echo")
    assert data_of(reply) == {"texts": ["investigate"], "data": [{"slo": "checkout"}]}


def test_the_request_is_a_blocking_json_rpc_message_send():
    seen = []

    def handler(http_request):
        seen.append(http_request)
        return Response(500)

    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=mock_client(handler))
    inbound = request(TextPart(text="go"), DataPart(data={"slo": "checkout"}))
    actor.handle(inbound, context())
    body = loads(seen[0].content)
    assert seen[0].method == "POST" and str(seen[0].url) == URL
    assert seen[0].headers["content-type"] == "application/json"
    assert body["method"] == "message/send" and body["id"] == inbound.id
    message = body["params"]["message"]
    assert message["role"] == "user" and message["messageId"] == inbound.id
    assert message["parts"] == [
        {"kind": "text", "text": "go"},
        {"kind": "data", "data": {"slo": "checkout"}},
    ]
    assert message["metadata"] == {"task_id": "inc-1", "sender": "commander", "act": "request"}
    assert "contextId" not in message
    assert body["params"]["configuration"]["blocking"] is True


def test_a_failed_remote_task_is_an_error_reply():
    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=TestClient(echo_app()))
    inbound = request(DataPart(data={"fail": True}))
    [reply] = actor.handle(inbound, context())
    assert reply.act is Act.ERROR and reply.recipient == "commander"
    assert reply.in_reply_to == inbound.id
    assert data_of(reply) == {"error": "remote-failed", "remote": {"error": "invalid-claims"}}


@pytest.mark.parametrize(
    "respond,error",
    [
        (lambda r: Response(403, json={"Message": "Forbidden"}), "remote-status"),
        (lambda r: Response(200, content=b"not json"), "remote-invalid-reply"),
        (lambda r: Response(200, json={"jsonrpc": "2.0", "id": "x"}), "remote-invalid-reply"),
        (
            lambda r: Response(
                200,
                json={"jsonrpc": "2.0", "id": "x", "error": {"code": -32603, "message": "boom"}},
            ),
            "remote-error",
        ),
    ],
)
def test_bad_replies_become_error_messages(respond, error):
    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=mock_client(respond))
    [reply] = actor.handle(request(TextPart(text="go")), context())
    assert reply.act is Act.ERROR and data_of(reply)["error"] == error


def test_an_unreachable_peer_is_an_error_reply_not_an_exception():
    def refuse(http_request):
        raise ConnectError("refused", request=http_request)

    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=mock_client(refuse))
    [reply] = actor.handle(request(TextPart(text="go")), context())
    assert reply.act is Act.ERROR and data_of(reply) == {
        "error": "remote-unreachable",
        "detail": "ConnectError",
    }


def test_a_failing_signer_is_an_error_reply_not_an_exception():
    def broken(method, url, headers, body):
        raise RuntimeError("no credentials")

    actor = RemoteActor("events-analyst", URL, signer=broken, client=TestClient(echo_app()))
    [reply] = actor.handle(request(TextPart(text="go")), context())
    assert reply.act is Act.ERROR and data_of(reply)["error"] == "remote-exception"


def test_query_capabilities_are_declared_and_effects_refused():
    actor = RemoteActor(
        "events-analyst", URL, signer=unsigned, capabilities=("look",), registry=REGISTRY
    )
    assert actor.name == "events-analyst" and actor.capabilities == ("look",)
    with pytest.raises(ValueError, match="push"):
        RemoteActor(
            "events-analyst", URL, signer=unsigned, capabilities=("push",), registry=REGISTRY
        )
    with pytest.raises(ValueError, match="registry"):
        RemoteActor("events-analyst", URL, signer=unsigned, capabilities=("look",))
    with pytest.raises(KeyError):
        RemoteActor(
            "events-analyst", URL, signer=unsigned, capabilities=("gone",), registry=REGISTRY
        )
    with pytest.raises(ValueError):
        RemoteActor("events.analyst", URL, signer=unsigned)


def test_the_remote_actor_never_calls_the_local_gateway():
    class Spy(ActorContext):
        def call(self, name, args, *, key=None):
            raise AssertionError("remote actor called the gateway")

    actor = RemoteActor(
        "events-analyst",
        URL,
        signer=unsigned,
        capabilities=("look",),
        registry=REGISTRY,
        client=TestClient(echo_app()),
    )
    spy = Spy(task_id="inc-1", facts={}, actor="events-analyst", capabilities=("look",))
    [reply] = actor.handle(request(TextPart(text="go")), spy)
    assert reply.act is Act.RESULT


def test_sigv4_signer_signs_for_the_lambda_function_url():
    seen = []

    def handler(http_request):
        seen.append(http_request)
        return Response(500)

    signer = sigv4_signer(Credentials("AKIDEXAMPLE", "secret", "token"), "us-east-1")
    url = "https://abc.lambda-url.us-east-1.on.aws/"
    actor = RemoteActor("events-analyst", url, signer=signer, client=mock_client(handler))
    actor.handle(request(TextPart(text="go")), context())
    headers = seen[0].headers
    assert (
        headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
        and "/us-east-1/lambda/aws4_request" in headers["authorization"]
    )
    assert headers["x-amz-security-token"] == "token" and "x-amz-date" in headers
    assert headers["content-type"] == "application/json"


def test_unsigned_keeps_the_headers():
    assert unsigned("POST", URL, {"a": "b"}, b"{}") == {"a": "b"}


def jsonrpc(request_body, result):
    return Response(200, json={"jsonrpc": "2.0", "id": request_body["id"], "result": result})


def test_a_direct_a2a_message_reply_is_a_result():
    def respond(http_request):
        body = loads(http_request.content)
        message = {
            "kind": "message",
            "role": "agent",
            "messageId": "r1",
            "parts": [{"kind": "data", "data": {"claims": []}}],
        }
        return jsonrpc(body, message)

    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=mock_client(respond))
    [reply] = actor.handle(request(TextPart(text="go")), context())
    assert reply.act is Act.RESULT and data_of(reply) == {"claims": []}


def test_an_answer_to_another_request_id_is_invalid():
    def respond(http_request):
        message = {"kind": "message", "role": "agent", "messageId": "r1", "parts": []}
        return Response(200, json={"jsonrpc": "2.0", "id": "someone-else", "result": message})

    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=mock_client(respond))
    [reply] = actor.handle(request(TextPart(text="go")), context())
    assert reply.act is Act.ERROR and data_of(reply) == {"error": "remote-invalid-reply"}


def test_a_reply_body_over_the_cap_is_refused():
    def respond(http_request):
        return Response(200, content=b"x" * (MAX_REPLY_BYTES + 1))

    actor = RemoteActor("events-analyst", URL, signer=unsigned, client=mock_client(respond))
    [reply] = actor.handle(request(TextPart(text="go")), context())
    assert reply.act is Act.ERROR
    assert data_of(reply) == {"error": "remote-too-large", "limit": MAX_REPLY_BYTES}


def traced(*entries, fail=False):
    return request(DataPart(data={"trace": list(entries), "fail": fail}))


def declared_actor():
    return RemoteActor(
        "events-analyst",
        URL,
        signer=unsigned,
        capabilities=("look",),
        registry=REGISTRY,
        client=TestClient(echo_app()),
    )


def test_the_trace_is_reported_filtered_to_declared_queries_and_kept_out_of_the_reply():
    looked = trace_entry("look", {"slo": "x"}, "ok", {"rows": [1]})
    forged = trace_entry("push", {}, "ok", {})
    junk = {"capability": "look", "input": 3}
    ctx = context()
    [reply] = declared_actor().handle(traced(looked, forged, junk, "nope"), ctx)
    assert reply.act is Act.RESULT
    assert ctx.reported == [looked]
    assert "trace" not in data_of(reply) and "calls" not in data_of(reply)


def test_the_trace_of_a_failed_task_is_reported_too():
    looked = trace_entry("look", {}, "error", None)
    ctx = context()
    [reply] = declared_actor().handle(traced(looked, fail=True), ctx)
    assert reply.act is Act.ERROR and ctx.reported == [looked]


def test_the_trace_is_capped():
    looked = trace_entry("look", {}, "ok", [])
    ctx = context()
    declared_actor().handle(traced(*[looked] * (MAX_REPORTED + 5)), ctx)
    assert len(ctx.reported) == MAX_REPORTED


def test_trace_entries_hash_results_and_cut_inputs():
    entry = trace_entry("look", {"q": "y" * 2000}, "ok", {"b": 1, "a": 2})
    assert len(entry["input"]) == MAX_INPUT_CHARACTERS
    assert entry == {**entry, "status": "ok", "capability": "look"}
    assert (
        entry["result_sha256"] == trace_entry("look", {}, "ok", {"a": 2, "b": 1})["result_sha256"]
    )
