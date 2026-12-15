import json
import sys
from base64 import b64encode
from decimal import Decimal
from io import StringIO
from pathlib import Path
from random import Random
from subprocess import run
from types import SimpleNamespace

import pytest
from incident_responder.config import load_slos
from incident_responder.world import DIMENSIONS
from orders import handler
from orders.core import Request, StoreThrottled, load_rules
from orders.flags import Flags
from orders.handler import DynamoStore, Runtime, lambda_handler, sli_metrics, to_request
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[3]
SLOS = load_slos(REPO / "apps" / "incident_responder" / "config" / "slos.yaml").slos


class MemoryStore:
    def __init__(self) -> None:
        self.orders: dict[str, dict] = {}

    def put_order(self, order: dict) -> None:
        self.orders[order["order_id"]] = order

    def get_order(self, order_id: str) -> dict | None:
        return self.orders.get(order_id)


def v2_event(
    method: str = "POST",
    path: str = "/checkout",
    body: str | None = '{"items": [{"sku": "sku-1", "quantity": 2}]}',
    headers: dict[str, str] | None = None,
    base64: bool = False,
) -> dict:
    return {
        "version": "2.0",
        "routeKey": f"{method} {path}",
        "rawPath": path,
        "rawQueryString": "",
        "headers": {"x-customer-tier": "pro", "x-customer-id": "cus_00042"}
        if headers is None
        else headers,
        "requestContext": {
            "requestId": "req-abc",
            "http": {"method": method, "path": path},
        },
        "body": b64encode(body.encode()).decode() if base64 and body is not None else body,
        "isBase64Encoded": base64,
    }


@pytest.fixture
def runtime(monkeypatch):
    log = StringIO()
    monkeypatch.setattr(handler.logger.registered_handler, "stream", log)
    store = MemoryStore()
    built: list[Runtime] = []

    def build() -> Runtime:
        current = Runtime(
            store=store,
            flags=lambda: Flags(),
            slos=load_rules("[" + ",".join(s.model_dump_json() for s in SLOS) + "]"),
            build_id="v41",
            function_version="17",
            rng=Random(1),
            clock=lambda: 100.0,
            sleep=lambda seconds: None,
        )
        built.append(current)
        return current

    monkeypatch.setattr(handler, "build_runtime", build)
    handler.reset_runtime()
    yield SimpleNamespace(store=store, built=built, log=log)
    handler.reset_runtime()


def lines(runtime, capsys) -> list[dict]:
    text = runtime.log.getvalue() + capsys.readouterr().out
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_importing_the_handler_loads_no_aws_sdk():
    probe = (
        "import sys, aws_lambda_powertools; before = set(sys.modules); import orders.handler; "
        "added = set(sys.modules) - before; "
        "print('boto3' in sys.modules, any(m.startswith(('boto3', 'botocore')) for m in added))"
    )
    result = run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["False", "False"]


def test_flag_errors_are_logged_as_warnings_with_their_type(runtime):
    handler.log_flag_error(TimeoutError("ssm"))
    try:
        Flags.model_validate_json('{"throttle_rate": 7}')
    except ValidationError as error:
        handler.log_flag_error(error)
    logged = [json.loads(line) for line in runtime.log.getvalue().splitlines()]
    assert [(e["level"], e["error_type"]) for e in logged] == [
        ("WARNING", "TimeoutError"),
        ("WARNING", "ValidationError"),
    ]
    assert "invalid" in logged[1]["message"]


def test_store_errors_are_logged_with_their_traceback(runtime):
    try:
        raise ConnectionError("endpoint unreachable")
    except ConnectionError as error:
        handler.log_store_error(error)
    logged = json.loads(runtime.log.getvalue())
    assert (logged["level"], logged["error_type"]) == ("ERROR", "ConnectionError")
    assert "ConnectionError" in logged["exception"]


def test_v2_payload_maps_to_a_request():
    request = to_request(v2_event())
    assert request == Request(
        method="POST",
        path="/checkout",
        customer_id="cus_00042",
        customer_tier="pro",
        body={"items": [{"sku": "sku-1", "quantity": 2}]},
    )


def test_base64_body_is_decoded_and_missing_headers_default():
    request = to_request(v2_event(base64=True, headers={}))
    assert request.body == {"items": [{"sku": "sku-1", "quantity": 2}]}
    assert (request.customer_id, request.customer_tier) == ("anonymous", "free")


@pytest.mark.parametrize("body", [None, "", "{oops", "[1, 2]"])
def test_unreadable_bodies_become_empty(body):
    assert to_request(v2_event(body=body)).body == {}


def test_deeply_nested_body_is_handled_like_malformed_json(runtime, capsys):
    nested = "[" * 100_000 + "]" * 100_000
    assert to_request(v2_event(body=nested)).body == {}
    response = lambda_handler(v2_event(body=nested), None)
    assert response["statusCode"] == 400
    out = lines(runtime, capsys)
    assert any(line.get("message") == "request" for line in out)
    assert any("_aws" in line for line in out)


def test_handler_serves_logs_the_wide_event_and_publishes_sli(runtime, capsys):
    response = lambda_handler(v2_event(), None)
    assert response["statusCode"] == 200
    assert response["headers"]["content-type"] == "application/json"
    order_id = json.loads(response["body"])["order_id"]
    assert order_id in runtime.store.orders
    out = lines(runtime, capsys)
    logged = next(line for line in out if line.get("message") == "request")
    assert set(DIMENSIONS) - set(logged) == {"error_type"}
    checked = ("request_id", "endpoint", "customer_id", "customer_tier", "cold_start")
    assert {k: logged[k] for k in checked} == {
        "request_id": "req-abc",
        "endpoint": "POST /checkout",
        "customer_id": "cus_00042",
        "customer_tier": "pro",
        "cold_start": True,
    }
    blobs = [line for line in out if "_aws" in line]
    assert {b["Slo"]: (b["GoodEvents"], b["TotalEvents"]) for b in blobs} == {
        "checkout-availability": ([1.0], [1.0]),
        "checkout-latency": ([1.0], [1.0]),
    }


def test_runtime_is_built_once_and_only_the_first_request_is_cold(runtime, capsys):
    lambda_handler(v2_event(), None)
    lambda_handler(v2_event(method="GET", path="/catalog", body=None), None)
    logged = [line for line in lines(runtime, capsys) if line.get("message") == "request"]
    assert [line["cold_start"] for line in logged] == [True, False]
    assert len(runtime.built) == 1


def test_endpoints_without_slos_publish_no_metrics(runtime, capsys):
    response = lambda_handler(v2_event(method="GET", path="/catalog", body=None), None)
    assert response["statusCode"] == 200
    assert [line for line in lines(runtime, capsys) if "_aws" in line] == []


def test_sli_metrics_use_the_slo_dimension_only(monkeypatch):
    monkeypatch.setenv("POWERTOOLS_SERVICE_NAME", "orders")
    blobs = sli_metrics({"checkout-latency": (0, 1)})
    assert len(blobs) == 1
    blob = blobs[0]
    directive = blob["_aws"]["CloudWatchMetrics"][0]
    assert directive["Namespace"] == "Orders/SLI"
    assert directive["Dimensions"] == [["Slo"]]
    assert {m["Name"] for m in directive["Metrics"]} == {"GoodEvents", "TotalEvents"}
    assert (blob["Slo"], blob["GoodEvents"], blob["TotalEvents"]) == (
        "checkout-latency",
        [0.0],
        [1.0],
    )
    assert "service" not in blob


class FakeTable:
    def __init__(self, error: Exception | None = None) -> None:
        self.items: dict[str, dict] = {}
        self.error = error

    def put_item(self, Item: dict) -> dict:
        if self.error:
            raise self.error
        self.items[Item["pk"]] = Item
        return {}

    def get_item(self, Key: dict) -> dict:
        if self.error:
            raise self.error
        item = self.items.get(Key["pk"])
        return {"Item": item} if item else {}


class FakeClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


def test_dynamo_store_keys_by_order_id_and_round_trips_numbers():
    table = FakeTable()
    store = DynamoStore(table)
    order = {
        "order_id": "ord_1",
        "customer_id": "c",
        "items": [{"q": 2, "w": 1.5}],
        "created_at": 9,
    }
    store.put_order(order)
    assert table.items["ord_1"]["pk"] == "ord_1"
    assert table.items["ord_1"]["items"][0]["w"] == Decimal("1.5")
    assert store.get_order("ord_1") == order
    assert store.get_order("ord_2") is None


@pytest.mark.parametrize(
    "code",
    ["ProvisionedThroughputExceededException", "ThrottlingException", "RequestLimitExceeded"],
)
def test_dynamo_store_reports_throttling_as_store_throttled(code):
    store = DynamoStore(FakeTable(FakeClientError(code)))
    with pytest.raises(StoreThrottled):
        store.put_order({"order_id": "ord_1"})
    with pytest.raises(StoreThrottled):
        store.get_order("ord_1")


def test_dynamo_store_lets_other_errors_through():
    store = DynamoStore(FakeTable(FakeClientError("AccessDeniedException")))
    with pytest.raises(FakeClientError):
        store.put_order({"order_id": "ord_1"})
