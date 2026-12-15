from collections.abc import Iterator
from threading import Lock
from typing import Any

from boto3 import client
from moto import mock_aws
from moto.core.botocore_stubber import BotocoreStubber
from primitives_aws.dynamodb import create_tables
from pytest import MonkeyPatch, fixture

TABLES = {
    "ledger": "ledger",
    "leases": "leases",
    "knowledge": "knowledge",
    "checkpoints": "checkpoints",
}


@fixture
def aws_env(monkeypatch: MonkeyPatch) -> None:
    for name, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SECURITY_TOKEN": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_REGION": "us-east-1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_PROFILE", raising=False)


@fixture
def mocked_aws(aws_env: None, monkeypatch: MonkeyPatch) -> Iterator[None]:
    """Run moto with each request applied atomically, as AWS services apply them server-side.

    moto's in-process backends are not thread-safe, so concurrent clients would otherwise
    observe torn state that real DynamoDB never exposes; requests still interleave freely.
    """
    lock = Lock()
    process = BotocoreStubber.process_request

    def serialized(self: BotocoreStubber, request: Any) -> Any:
        with lock:
            return process(self, request)

    monkeypatch.setattr(BotocoreStubber, "process_request", serialized)
    with mock_aws():
        yield


@fixture
def dynamodb(mocked_aws: None) -> Any:
    ddb = client("dynamodb", region_name="us-east-1")
    create_tables(ddb, **TABLES)
    return ddb


@fixture
def tables() -> dict[str, str]:
    return dict(TABLES)
