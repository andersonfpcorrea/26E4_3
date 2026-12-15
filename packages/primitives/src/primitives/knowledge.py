from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel


class Document(BaseModel, frozen=True):
    """A source text with a stable id and exact-match string metadata."""

    id: str
    text: str
    metadata: dict[str, str] = {}


class Passage(BaseModel, frozen=True):
    """A retrieved chunk of a Document with its relevance score."""

    document_id: str
    text: str
    score: float
    metadata: dict[str, str]


class Embedder(Protocol):
    """Maps texts to fixed-length dense vectors, one per input, in order."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text."""
        ...


class KnowledgeStore(Protocol):
    """Chunked, searchable document corpus with metadata filtering."""

    def ingest(self, document: Document) -> int:
        """Store the document, replacing any prior one with the same id; return the chunk count."""
        ...

    def search(
        self, query: str, k: int = 5, filters: Mapping[str, str] | None = None
    ) -> list[Passage]:
        """Return up to k passages by descending relevance whose metadata matches every filter."""
        ...


def chunk(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most max_chars, packing whole paragraphs first.

    Paragraphs longer than max_chars are cut into windows that share overlap characters.
    """
    step = max(1, max_chars - max(0, min(overlap, max_chars - 1)))
    pieces: list[str] = []
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        start = 0
        while start < len(paragraph):
            pieces.append(paragraph[start : start + max_chars])
            if start + max_chars >= len(paragraph):
                break
            start += step
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 2 + len(piece) <= max_chars:
            current = f"{current}\n\n{piece}"
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks
