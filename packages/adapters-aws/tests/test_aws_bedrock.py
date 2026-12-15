from io import BytesIO
from json import dumps
from typing import Any

from boto3 import client
from botocore.response import StreamingBody
from botocore.stub import Stubber
from langchain_aws import ChatBedrockConverse
from primitives_aws.bedrock import BedrockEmbedder, bedrock_models
from pytest import fixture, mark, raises

TITAN = "amazon.titan-embed-text-v2:0"


@fixture
def runtime(aws_env: None) -> Any:
    return client("bedrock-runtime", region_name="us-east-1")


def _titan_response(vector: list[float]) -> dict[str, Any]:
    payload = dumps({"embedding": vector, "inputTextTokenCount": 3}).encode()
    return {
        "body": StreamingBody(BytesIO(payload), len(payload)),
        "contentType": "application/json",
    }


def _titan_request(text: str, dimensions: int = 256) -> dict[str, Any]:
    return {
        "modelId": TITAN,
        "body": dumps({"inputText": text, "dimensions": dimensions, "normalize": True}),
        "contentType": "application/json",
        "accept": "application/json",
    }


def test_embedder_sends_one_titan_request_per_text_and_returns_vectors_in_order(
    runtime: Any,
) -> None:
    with Stubber(runtime) as stub:
        stub.add_response("invoke_model", _titan_response([0.1, 0.2]), _titan_request("alpha"))
        stub.add_response("invoke_model", _titan_response([0.3, 0.4]), _titan_request("beta"))
        vectors = BedrockEmbedder(client=runtime).embed(["alpha", "beta"])
        stub.assert_no_pending_responses()
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]


def test_embedder_passes_configured_model_and_dimensions(runtime: Any) -> None:
    request = _titan_request("x", dimensions=512) | {"modelId": "custom-model"}
    with Stubber(runtime) as stub:
        stub.add_response("invoke_model", _titan_response([1.0]), request)
        vectors = BedrockEmbedder("custom-model", client=runtime, dimensions=512).embed(["x"])
    assert vectors == [[1.0]]


def test_embedder_returns_nothing_for_no_texts(runtime: Any) -> None:
    with Stubber(runtime) as stub:
        assert BedrockEmbedder(client=runtime).embed([]) == []
        stub.assert_no_pending_responses()


def test_embedder_builds_its_own_client_when_none_is_given(aws_env: None) -> None:
    assert BedrockEmbedder().embed([]) == []


def test_models_build_a_converse_model_per_role_with_its_model_id(runtime: Any) -> None:
    factory = bedrock_models(
        {"commander": "amazon.nova-pro-v1:0", "skeptic": "amazon.nova-micro-v1:0"},
        temperature=0.2,
        client=runtime,
    )
    commander = factory("commander")
    skeptic = factory("skeptic")
    assert isinstance(commander, ChatBedrockConverse)
    assert commander.model_id == "amazon.nova-pro-v1:0"
    assert skeptic.model_id == "amazon.nova-micro-v1:0"
    assert commander.temperature == 0.2
    assert commander.client is runtime


def test_models_reject_unknown_roles(runtime: Any) -> None:
    factory = bedrock_models({"commander": "amazon.nova-pro-v1:0"}, client=runtime)
    with raises(KeyError):
        factory("auditor")


def test_models_without_a_client_construct_offline(aws_env: None) -> None:
    model = bedrock_models({"commander": "amazon.nova-pro-v1:0"}, region="eu-west-1")("commander")
    assert model.model_id == "amazon.nova-pro-v1:0"
    assert model.region_name == "eu-west-1"


def test_embedder_returns_zero_vectors_for_blank_text_without_calling_the_service(
    runtime: Any,
) -> None:
    with Stubber(runtime) as stub:
        stub.add_response("invoke_model", _titan_response([0.5]), _titan_request("real", 512))
        vectors = BedrockEmbedder(client=runtime, dimensions=512).embed(["", "  \n", "real"])
        stub.assert_no_pending_responses()
    assert vectors == [[0.0] * 512, [0.0] * 512, [0.5]]


@mark.parametrize("dimensions", [0, 128, 300, 2048])
def test_embedder_rejects_unsupported_dimensions(runtime: Any, dimensions: int) -> None:
    with raises(ValueError, match="dimensions"):
        BedrockEmbedder(client=runtime, dimensions=dimensions)


def test_embedder_region_applies_to_its_own_client(aws_env: None) -> None:
    embedder = BedrockEmbedder(region="eu-west-1")
    assert embedder._client.meta.region_name == "eu-west-1"


def test_models_default_to_zero_temperature_and_1024_max_tokens(runtime: Any) -> None:
    model = bedrock_models({"commander": "m"}, client=runtime)("commander")
    assert model.temperature == 0.0
    assert model.max_tokens == 1024


def test_models_pass_max_tokens_through(runtime: Any) -> None:
    model = bedrock_models({"commander": "m"}, max_tokens=300, client=runtime)("commander")
    assert model.max_tokens == 300
