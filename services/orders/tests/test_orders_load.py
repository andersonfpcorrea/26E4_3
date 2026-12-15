import json
from collections import Counter
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest
from orders import load
from orders.core import CATALOG_ITEMS, MAX_BODY_BYTES, MAX_ITEMS, TIERS, route


def test_tier_mix_over_the_customer_pool_is_5_pro_25_team_70_free() -> None:
    tiers = Counter(load.customer_tier(customer) for customer in load.CUSTOMER_POOL)
    total = len(load.CUSTOMER_POOL)
    assert abs(tiers["pro"] / total - 0.05) < 0.03
    assert abs(tiers["team"] / total - 0.25) < 0.03
    assert abs(tiers["free"] / total - 0.70) < 0.03


def test_a_customer_always_has_the_same_tier() -> None:
    seen: dict[str, set[str]] = {}
    for minute in range(5):
        for request in load.plan_requests(minute, rate_per_minute=500, seed=minute):
            headers = request["headers"]
            seen.setdefault(headers["x-customer-id"], set()).add(headers["x-customer-tier"])
    assert seen
    assert all(len(tiers) == 1 for tiers in seen.values())
    assert all(tiers == {load.customer_tier(customer)} for customer, tiers in seen.items())


def test_about_70_percent_are_checkouts() -> None:
    requests = load.plan_requests(3, rate_per_minute=10_000, seed=1)
    checkouts = sum(request["method"] == "POST" for request in requests)
    assert abs(checkouts / len(requests) - 0.70) < 0.03


def test_plan_has_rate_per_minute_requests_and_is_deterministic_for_a_seed() -> None:
    first = load.plan_requests(5, rate_per_minute=120, seed=42)
    assert len(first) == 120
    assert first == load.plan_requests(5, rate_per_minute=120, seed=42)
    assert first != load.plan_requests(5, rate_per_minute=120, seed=43)
    assert first != load.plan_requests(6, rate_per_minute=120, seed=42)


def test_planned_requests_are_valid_for_the_service() -> None:
    for request in load.plan_requests(0, rate_per_minute=2_000, seed=3):
        assert request["headers"]["x-customer-tier"] in TIERS
        assert 0 < len(request["headers"]["x-customer-id"]) <= 64
        endpoint, _ = route(request["method"], request["path"].replace("{id}", "x"))
        assert endpoint in {"POST /checkout", "GET /orders/{id}", "GET /catalog"}
        if request["method"] == "POST":
            body = request["body"]
            assert 1 <= len(body["items"]) <= MAX_ITEMS
            assert len(json.dumps(body).encode()) <= MAX_BODY_BYTES
        else:
            assert request["body"] is None


def test_customer_ids_come_from_a_fixed_pool() -> None:
    requests = load.plan_requests(0, rate_per_minute=5_000, seed=9)
    ids = {request["headers"]["x-customer-id"] for request in requests}
    assert ids <= set(load.CUSTOMER_POOL)
    assert len(ids) > 10


class _Response:
    def __init__(self, status: int, body: dict) -> None:
        self.status = status
        self._body = json.dumps(body).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _Recorder:
    def __init__(self, fail: object = None) -> None:
        self.calls: list[tuple[str, str, dict, float]] = []
        self.fail = fail

    def __call__(self, request, timeout: float):
        self.calls.append((request.full_url, request.get_method(), dict(request.headers), timeout))
        if self.fail is not None:
            raise self.fail
        if request.get_method() == "POST":
            return _Response(200, {"order_id": f"ord_{len(self.calls)}"})
        return _Response(200, {"items": []})


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_URL", "https://api.example.test/")
    monkeypatch.setenv("RATE_PER_MINUTE", "40")


def test_handler_only_targets_api_url_and_ignores_the_event(
    monkeypatch: pytest.MonkeyPatch, env: None
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(load, "urlopen", recorder)
    result = load.lambda_handler(
        {"API_URL": "https://evil.test", "url": "https://evil.test/x", "rate": 5}, None
    )
    assert result["sent"] == 40
    assert len(recorder.calls) == 40
    assert all(url.startswith("https://api.example.test/") for url, *_ in recorder.calls)
    assert not any("evil" in url for url, *_ in recorder.calls)
    assert all(timeout == load.REQUEST_TIMEOUT_SECONDS for *_, timeout in recorder.calls)


def test_handler_reads_back_only_orders_it_created(
    monkeypatch: pytest.MonkeyPatch, env: None
) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(load, "urlopen", recorder)
    load.lambda_handler({}, None)
    created = {f"ord_{index}" for index in range(1, 41)}
    for url, method, *_ in recorder.calls:
        path = url.removeprefix("https://api.example.test")
        if method == "GET" and path.startswith("/orders/"):
            assert path.removeprefix("/orders/") in created
            assert "{id}" not in path


def test_handler_falls_back_to_catalog_when_no_order_was_created(
    monkeypatch: pytest.MonkeyPatch, env: None
) -> None:
    def fail_post(request, timeout: float):
        if request.get_method() == "POST":
            return _Response(500, {})
        return _Response(200, {})

    monkeypatch.setattr(load, "urlopen", fail_post)
    seen: list[str] = []
    original = load.urlopen

    def spy(request, timeout: float):
        seen.append(request.full_url)
        return original(request, timeout)

    monkeypatch.setattr(load, "urlopen", spy)
    load.lambda_handler({}, None)
    assert not any("/orders/" in url for url in seen)


def test_handler_counts_http_and_network_errors_without_raising(
    monkeypatch: pytest.MonkeyPatch, env: None
) -> None:
    error = HTTPError("https://api.example.test/x", 503, "unavailable", {}, BytesIO(b""))
    monkeypatch.setattr(load, "urlopen", _Recorder(fail=error))
    result = load.lambda_handler({}, None)
    assert result["server_errors"] == 40
    monkeypatch.setattr(load, "urlopen", _Recorder(fail=URLError("down")))
    assert load.lambda_handler({}, None)["failed"] == 40
    monkeypatch.setattr(load, "urlopen", _Recorder(fail=TimeoutError()))
    assert load.lambda_handler({}, None)["failed"] == 40


def test_time_budget_is_a_positive_number_of_seconds_under_a_minute() -> None:
    assert 0 < load.TIME_BUDGET_SECONDS < 60


def test_planned_skus_are_the_catalog_skus() -> None:
    assert set(load.SKUS) == {item["sku"] for item in CATALOG_ITEMS}
    used = {
        item["sku"]
        for request in load.plan_requests(0, rate_per_minute=500, seed=1)
        if request["body"]
        for item in request["body"]["items"]
    }
    assert used <= set(load.SKUS)


def test_http_error_responses_are_closed() -> None:
    body = BytesIO(b"")
    error = HTTPError("https://api.example.test/x", 503, "unavailable", {}, body)
    planned = {"method": "GET", "path": "/catalog", "headers": {}, "body": None}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(load, "urlopen", _Recorder(fail=error))
        assert load._send("https://api.example.test", planned) == (503, {})
    assert body.closed
