"""Amazon Bedrock adapters: Titan text embeddings and per-role Converse chat models."""

from collections.abc import Callable, Mapping, Sequence
from json import dumps, loads
from typing import Any

from boto3 import client as boto_client
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models import BaseChatModel

TITAN_DIMENSIONS = (256, 512, 1024)


class BedrockEmbedder:
    """Embedder backed by a Titan text embeddings model on Bedrock.

    Titan v2 has no batch API, so embed issues one invoke_model call per text in order.
    Vectors are unit-normalized by the service; blank text yields a zero vector without a
    service call. dimensions must be one of 256, 512 or 1024, else ValueError.
    """

    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        client: Any = None,
        dimensions: int = 256,
        region: str = "us-east-1",
    ) -> None:
        """Embed with model_id at dimensions through client, else a Bedrock client of region."""
        if dimensions not in TITAN_DIMENSIONS:
            raise ValueError(f"dimensions must be one of {TITAN_DIMENSIONS}, got {dimensions}")
        self._model_id = model_id
        self._client = (
            client if client is not None else boto_client("bedrock-runtime", region_name=region)
        )
        self._dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one normalized vector per text, in input order."""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        """The vector of one text from one invoke_model call; zeros for blank text."""
        if not text.strip():
            return [0.0] * self._dimensions
        response = self._client.invoke_model(
            modelId=self._model_id,
            body=dumps({"inputText": text, "dimensions": self._dimensions, "normalize": True}),
            contentType="application/json",
            accept="application/json",
        )
        return [float(value) for value in loads(response["body"].read())["embedding"]]


def bedrock_models(
    model_ids: Mapping[str, str],
    *,
    region: str = "us-east-1",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    client: Any = None,
) -> Callable[[str], BaseChatModel]:
    """Build a role-to-chat-model factory over Bedrock's Converse API.

    Each call returns a ChatBedrockConverse for the model id configured for that role; a
    role missing from model_ids raises KeyError. An injected client is shared by every
    model, which keeps construction free of credential lookups and network access.
    """
    ids = dict(model_ids)

    def model_for(role: str) -> BaseChatModel:
        """A fresh Converse chat model for role's configured model id."""
        return ChatBedrockConverse(
            model=ids[role],
            region_name=region,
            temperature=temperature,
            max_tokens=max_tokens,
            client=client,
        )

    return model_for
