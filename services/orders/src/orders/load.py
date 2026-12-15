"""Synthetic traffic for the orders API, driven by a one-minute schedule.

`plan_requests` decides a minute's worth of requests from a seed, so the same minute and
seed always plan the same traffic: customers come from a fixed pool whose tiers mix 5% pro,
25% team and 70% free with each customer keeping one tier, and about 70% are checkouts, the
rest split between the catalog and reads of orders created earlier in the same invocation.
`lambda_handler` sends the plan to the URL in the environment variable API_URL and nowhere
else: the event is never read, so it cannot redirect the traffic. HTTP and network errors
are counted, never raised.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from json import dumps, loads
from os import environ
from random import Random
from time import monotonic, time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from aws_lambda_powertools import Logger

from orders.core import CATALOG_ITEMS

CUSTOMER_POOL = tuple(f"cust-{index:03d}" for index in range(1, 61))
TIER_WEIGHTS = (("pro", 0.05), ("team", 0.25), ("free", 0.70))
TIER_SLOTS = 20
CHECKOUT_SHARE = 0.70
CATALOG_SHARE_OF_READS = 0.5
SKUS = tuple(item["sku"] for item in CATALOG_ITEMS)
ORDER_PATH = "/orders/{id}"
MAX_WORKERS = 8
REQUEST_TIMEOUT_SECONDS = 5
TIME_BUDGET_SECONDS = 40
DEFAULT_RATE_PER_MINUTE = 120

logger = Logger(service="orders-load")


def customer_tier(customer_id: str) -> str:
    """The tier of a pool customer, stable across requests and minutes.

    The id's numeric suffix picks one of 20 slots, so the pool splits 5/25/70 into
    pro/team/free exactly, whatever the seed or the minute.
    """
    slot = int(customer_id.rsplit("-", 1)[1]) % TIER_SLOTS
    position = (slot + 0.5) / TIER_SLOTS
    threshold = 0.0
    for tier, weight in TIER_WEIGHTS:
        threshold += weight
        if position < threshold:
            return tier
    return TIER_WEIGHTS[-1][0]


def plan_requests(minute: int, *, rate_per_minute: int, seed: int) -> list[dict]:
    """Plan rate_per_minute valid requests for a minute, deterministic for (minute, seed).

    Each request is a dict with `method`, `path`, `headers` (customer id and tier) and
    `body`. Order reads carry the template path `/orders/{id}`, resolved at send time to an
    order the invocation created, because only the service knows the ids it issues.
    """
    rng = Random(f"{seed}:{minute}")
    requests = []
    for _ in range(rate_per_minute):
        customer = rng.choice(CUSTOMER_POOL)
        headers = {"x-customer-id": customer, "x-customer-tier": customer_tier(customer)}
        if rng.random() < CHECKOUT_SHARE:
            items = [
                {"sku": rng.choice(SKUS), "quantity": rng.randint(1, 5)}
                for _ in range(rng.randint(1, 4))
            ]
            requests.append(
                {
                    "method": "POST",
                    "path": "/checkout",
                    "headers": headers,
                    "body": {"items": items},
                }
            )
        else:
            path = "/catalog" if rng.random() < CATALOG_SHARE_OF_READS else ORDER_PATH
            requests.append({"method": "GET", "path": path, "headers": headers, "body": None})
    return requests


def _send(base_url: str, planned: dict) -> tuple[int, dict]:
    """Send one planned request and return its status and JSON body.

    A status of 0 means the request never got an HTTP answer (timeout or network error).
    """
    data = dumps(planned["body"]).encode() if planned["body"] is not None else None
    headers = dict(planned["headers"])
    if data is not None:
        headers["content-type"] = "application/json"
    request = Request(
        base_url + planned["path"], data=data, headers=headers, method=planned["method"]
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status, raw = response.status, response.read()
    except HTTPError as error:
        error.close()
        return error.code, {}
    except (OSError, ValueError):
        return 0, {}
    try:
        parsed = loads(raw)
    except ValueError:
        return status, {}
    return status, parsed if isinstance(parsed, dict) else {}


def _run_batch(
    pool: ThreadPoolExecutor,
    base_url: str,
    batch: list[dict],
    deadline: float,
    tally: Counter,
) -> list[tuple[dict, dict]]:
    """Send a batch concurrently, count outcomes, and return each (request, body) pair."""

    def send(planned: dict) -> tuple[int, dict]:
        if monotonic() > deadline:
            return -1, {}
        return _send(base_url, planned)

    results = []
    for planned, (status, body) in zip(batch, pool.map(send, batch), strict=True):
        if status == -1:
            tally["skipped"] += 1
            continue
        tally["sent"] += 1
        if status == 0:
            tally["failed"] += 1
        elif status >= 500:
            tally["server_errors"] += 1
        elif status >= 400:
            tally["client_errors"] += 1
        else:
            tally["ok"] += 1
        results.append((planned, body))
    return results


def lambda_handler(event: object, context: object) -> dict:
    """Send this minute's planned traffic to API_URL and return the outcome counts.

    Checkouts go first so that order reads can target ids the API just issued, using the
    headers of the customer who created the order (reads are scoped to their customer);
    with no created order a read becomes a catalog request. The event is ignored.
    """
    base_url = environ["API_URL"].rstrip("/")
    rate = int(environ.get("RATE_PER_MINUTE", DEFAULT_RATE_PER_MINUTE))
    seed = int(environ.get("LOAD_SEED", "0"))
    minute = int(time() // 60)
    plan = plan_requests(minute, rate_per_minute=rate, seed=seed)
    deadline = monotonic() + TIME_BUDGET_SECONDS
    tally: Counter = Counter()
    checkouts = [planned for planned in plan if planned["method"] == "POST"]
    reads = [planned for planned in plan if planned["method"] == "GET"]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        created = [
            (body["order_id"], planned["headers"])
            for planned, body in _run_batch(pool, base_url, checkouts, deadline, tally)
            if "order_id" in body
        ]
        rng = Random(f"{seed}:{minute}:reads")
        resolved = [_resolve(read, created, rng) for read in reads]
        _run_batch(pool, base_url, resolved, deadline, tally)
    summary: dict[str, Any] = {
        key: tally[key]
        for key in ("sent", "ok", "client_errors", "server_errors", "failed", "skipped")
    }
    logger.info("load", extra=summary)
    return summary


def _resolve(read: dict, created: list[tuple[str, dict]], rng: Random) -> dict:
    """Point an order read at a created order, or at the catalog when none exists."""
    if read["path"] != ORDER_PATH:
        return read
    if not created:
        return {**read, "path": "/catalog"}
    order_id, headers = rng.choice(created)
    return {**read, "path": f"/orders/{order_id}", "headers": headers}
