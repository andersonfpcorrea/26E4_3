"""AWS Lambda adapter of the orders service behind an API Gateway HTTP API (payload v2).

The adapter turns the payload into a Request, runs the core, logs the wide event as one
structured JSON line (Powertools omits null fields, which log queries read as null) and
publishes one EMF record per matching SLO with `GoodEvents` and `TotalEvents` under the
`Orders/SLI` namespace and the single dimension `Slo`.

AWS clients are created on the first invocation by `build_runtime`, never at import, so
tests replace that factory and never reach AWS. The environment provides TABLE_NAME,
FLAGS_PARAMETER, BUILD_ID and SLOS (a JSON list of SLO definitions).

Identity is demo-only: the customer id and tier come from the `x-customer-id` and
`x-customer-tier` headers because the target API has no authorizer, so any caller can claim
any customer. A production service would take the identity from the authorizer context of
the request (`requestContext.authorizer`) and ignore such headers.
"""

from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from json import JSONDecodeError, dumps, loads
from os import environ
from random import Random
from time import sleep, time
from typing import Any, Protocol

from aws_lambda_powertools import Logger
from aws_lambda_powertools.metrics import MetricUnit
from aws_lambda_powertools.metrics.provider.cloudwatch_emf.cloudwatch import (
    AmazonCloudWatchEMFProvider,
)
from pydantic import ValidationError

from orders.core import Objective, Request, Store, StoreThrottled, handle, load_rules, sli
from orders.flags import CachedFlags, Flags

NAMESPACE = "Orders/SLI"
THROTTLE_CODES = frozenset(
    {"ProvisionedThroughputExceededException", "ThrottlingException", "RequestLimitExceeded"}
)

logger = Logger()


class Table(Protocol):
    """The subset of a boto3 DynamoDB Table resource the store uses."""

    def put_item(self, *, Item: dict) -> Any:
        """Write one item."""
        ...

    def get_item(self, *, Key: dict) -> Any:
        """Read one item by key."""
        ...


class DynamoStore:
    """Orders in a DynamoDB table with string partition key `pk` holding the order id.

    Numbers are stored as Decimal, as DynamoDB requires, and read back as int or float;
    throttling errors surface as StoreThrottled so the core tells the same story for real
    and injected throttling.
    """

    def __init__(self, table: Table) -> None:
        """Store orders in table."""
        self._table = table

    def put_order(self, order: dict) -> None:
        """Write order under its order id."""
        item = loads(dumps(order), parse_float=Decimal)
        with _throttling_as_store_throttled():
            self._table.put_item(Item={**item, "pk": order["order_id"]})

    def get_order(self, order_id: str) -> dict | None:
        """Return the order with order_id, or None."""
        with _throttling_as_store_throttled():
            item = self._table.get_item(Key={"pk": order_id}).get("Item")
        if item is None:
            return None
        return _from_dynamo({k: v for k, v in item.items() if k != "pk"})


@contextmanager
def _throttling_as_store_throttled() -> Iterator[None]:
    """Re-raise AWS throttling errors of the enclosed call as StoreThrottled, others unchanged."""
    try:
        yield
    except Exception as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if code in THROTTLE_CODES:
            raise StoreThrottled(code) from error
        raise


def _from_dynamo(value: Any) -> Any:
    """Turn the Decimals of a DynamoDB item back into int or float, recursively."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: _from_dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_dynamo(v) for v in value]
    return value


@dataclass(frozen=True)
class Runtime:
    """Everything a request needs besides itself, built once per execution environment."""

    store: Store
    flags: Callable[[], Flags]
    slos: tuple[Objective, ...]
    build_id: str
    function_version: str
    rng: Random
    clock: Callable[[], float]
    sleep: Callable[[float], None]


def build_runtime() -> Runtime:
    """Create the AWS-backed runtime from the environment: DynamoDB, SSM flags and SLOs."""
    from boto3 import client, resource
    from botocore.config import Config

    ssm = client(
        "ssm",
        config=Config(
            connect_timeout=1, read_timeout=2, retries={"max_attempts": 2, "mode": "standard"}
        ),
    )
    parameter = environ["FLAGS_PARAMETER"]

    def load_flags() -> str | None:
        return ssm.get_parameter(Name=parameter)["Parameter"]["Value"]

    return Runtime(
        store=DynamoStore(resource("dynamodb").Table(environ["TABLE_NAME"])),
        flags=CachedFlags(load_flags, time, on_error=log_flag_error).current,
        slos=load_rules(environ.get("SLOS")),
        build_id=environ.get("BUILD_ID", "unknown"),
        function_version=environ.get("AWS_LAMBDA_FUNCTION_VERSION", "$LATEST"),
        rng=Random(),
        clock=time,
        sleep=sleep,
    )


def log_flag_error(error: Exception) -> None:
    """Warn that the fault flags could not be used, naming the error type."""
    if isinstance(error, ValidationError):
        message = "fault flags document invalid, serving defaults"
    else:
        message = "fault flags unreadable, keeping the last flags"
    logger.warning(message, extra={"error_type": type(error).__name__})


def log_store_error(error: Exception) -> None:
    """Log an unexpected store failure with its traceback."""
    logger.error("store call failed", exc_info=error, extra={"error_type": type(error).__name__})


_runtime: dict[str, Runtime] = {}


def reset_runtime() -> None:
    """Forget the runtime, so the next invocation builds a fresh one and counts as cold."""
    _runtime.clear()


def _current_runtime() -> tuple[Runtime, bool]:
    """Return the runtime, building it on first use, and whether this use was the cold start."""
    cold = "current" not in _runtime
    if cold:
        _runtime["current"] = build_runtime()
    return _runtime["current"], cold


def to_request(event: Mapping[str, Any]) -> Request:
    """Map an HTTP API payload v2 to a Request; an unreadable body becomes empty."""
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    return Request(
        method=event["requestContext"]["http"]["method"],
        path=event.get("rawPath") or event["requestContext"]["http"]["path"],
        customer_id=headers.get("x-customer-id", "anonymous"),
        customer_tier=headers.get("x-customer-tier", "free"),
        body=_body(event),
    )


def _body(event: Mapping[str, Any]) -> dict:
    """The JSON object in the payload body, or an empty dict when there is none."""
    raw = event.get("body")
    if not raw:
        return {}
    try:
        text = b64decode(raw).decode() if event.get("isBase64Encoded") else raw
        parsed = loads(text)
    except (Base64Error, UnicodeDecodeError, JSONDecodeError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def sli_metrics(counts: Mapping[str, tuple[int, int]]) -> list[dict]:
    """Shape one EMF record per SLO with GoodEvents and TotalEvents and only the Slo dimension."""
    records = []
    for name, (good, total) in counts.items():
        provider = AmazonCloudWatchEMFProvider(namespace=NAMESPACE, service="")
        provider.add_dimension(name="Slo", value=name)
        provider.add_metric(name="GoodEvents", unit=MetricUnit.Count, value=good)
        provider.add_metric(name="TotalEvents", unit=MetricUnit.Count, value=total)
        records.append(provider.serialize_metric_set())
    return records


def lambda_handler(event: dict, context: object) -> dict:
    """Serve one HTTP API request, log its wide event and publish its SLI metrics."""
    runtime, cold = _current_runtime()
    request = to_request(event)
    status, body, wide = handle(
        request,
        store=runtime.store,
        flags=runtime.flags(),
        build_id=runtime.build_id,
        function_version=runtime.function_version,
        rng=runtime.rng,
        clock=runtime.clock,
        sleep=runtime.sleep,
        request_id=event.get("requestContext", {}).get("requestId"),
        cold_start=cold,
        on_store_error=log_store_error,
    )
    logger.info("request", extra=wide)
    for record in sli_metrics(sli(wide, runtime.slos)):
        print(dumps(record))
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": dumps(body, default=str),
    }
