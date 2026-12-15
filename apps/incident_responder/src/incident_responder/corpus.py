"""The operational knowledge corpus: runbooks and postmortems as searchable documents.

A corpus file is markdown with optional YAML front matter between `---` lines. Front matter
keys of shipped files become document metadata as strings; `kind` comes from the folder,
and `synthetic` and `source` are always present. Documents written by agents are untrusted:
they live under their own id namespace with fixed metadata, so they cannot poison or
replace the shipped corpus.
"""

from pathlib import Path
from typing import Literal

from primitives.knowledge import Document, KnowledgeStore
from yaml import YAMLError, safe_load

Kind = Literal["runbook", "postmortem"]
FOLDERS: dict[str, Kind] = {"runbooks": "runbook", "postmortems": "postmortem"}
FENCE = "---"
AGENT_NAMESPACE = "agent"


def _split_fence(text: str) -> tuple[str | None, str]:
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != FENCE:
        return None, text
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == FENCE:
            return "\n".join(lines[1:index]), "\n".join(lines[index + 1 :]).strip()
    return None, text


def _parse_header(header: str | None) -> dict[str, object]:
    if header is None:
        return {}
    try:
        meta = safe_load(header)
    except YAMLError:
        return {}
    return meta if isinstance(meta, dict) else {}


def _as_metadata(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def corpus_document(document_id: str, text: str, kind: Kind) -> Document:
    """Turn a shipped, trusted markdown file into a Document of the given kind.

    Front matter is removed from the searchable text and kept as metadata; malformed front
    matter is ignored. `kind`, `source` ("corpus") and `synthetic` cannot be overridden.
    """
    header, body = _split_fence(text)
    meta = _parse_header(header)
    metadata = {str(k): _as_metadata(v) for k, v in meta.items()}
    metadata["synthetic"] = _as_metadata(meta.get("synthetic", False) is True)
    metadata["kind"] = kind
    metadata["source"] = "corpus"
    return Document(id=document_id, text=body, metadata=metadata)


def agent_document(document_id: str, text: str) -> Document:
    """Turn text written by an agent into an untrusted postmortem in the agent namespace.

    The stored id is `agent/<document_id>`, so it can never replace a shipped runbook or
    postmortem. Metadata is fixed (kind postmortem, synthetic, source agent); any front
    matter in the text is dropped without being parsed.
    """
    _, body = _split_fence(text)
    return Document(
        id=f"{AGENT_NAMESPACE}/{document_id}",
        text=body,
        metadata={"kind": "postmortem", "synthetic": "true", "source": "agent"},
    )


def ingest_corpus(store: KnowledgeStore, root: Path) -> int:
    """Ingest every markdown file under root's runbooks and postmortems folders.

    Documents are named `<folder>/<file stem>`, so re-ingesting replaces them. Missing
    folders contribute nothing. Returns the number of documents ingested.
    """
    ingested = 0
    for folder, kind in FOLDERS.items():
        for path in sorted((root / folder).glob("*.md")):
            store.ingest(corpus_document(f"{folder}/{path.stem}", path.read_text(), kind))
            ingested += 1
    return ingested
