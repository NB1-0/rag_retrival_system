from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import re
import time
from typing import Dict, List, Sequence

from rag.chunk_db import fetch_chunks, store_document_chunks
from rag.embeddings import EMBEDDING_DIMENSION, EMBEDDING_NAME, embed_text, embed_texts
from rag.index_context import DocumentIndexContext

try:
    from pinecone.grpc import PineconeGRPC as PineconeClient
    from pinecone import ServerlessSpec
    from pinecone.exceptions import PineconeApiException
except ImportError:  # pragma: no cover - optional dependency at runtime.
    try:
        from pinecone import Pinecone as PineconeClient, ServerlessSpec
        from pinecone.exceptions import PineconeApiException
    except ImportError:  # pragma: no cover - optional dependency at runtime.
        PineconeClient = None
        ServerlessSpec = None
        PineconeApiException = None


DEFAULT_INDEX_NAME = "keyword-ret-sys"
DEFAULT_CLOUD = "aws"
DEFAULT_REGION = "us-east-1"
INDEX_WAIT_TIMEOUT_SECONDS = 30
INDEX_WAIT_INTERVAL_SECONDS = 1
INDEX_TAGS = {
    "app": "keyword-retrieval-lab",
    "embedding": EMBEDDING_NAME,
}


@dataclass(frozen=True)
class PineconeIndexInfo:
    index_name: str
    index_host: str
    namespace: str
    document_id: str
    document_count: int
    db_path: str
    embedding_name: str = EMBEDDING_NAME


def _require_pinecone():
    if PineconeClient is None or ServerlessSpec is None:
        raise RuntimeError(
            "Pinecone support is not installed. Run `pip install -r requirements.txt` and retry."
        )
    return PineconeClient


def _require_api_key() -> str:
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Set `PINECONE_API_KEY` to enable Pinecone indexing and retrieval."
        )
    return api_key


def _read_field(value: object, field_name: str):
    if isinstance(value, dict):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _sanitize_index_name(value: str) -> str:
    name = re.sub(r"[^a-z0-9-]+", "-", value.strip().lower())
    name = re.sub(r"-{2,}", "-", name).strip("-")
    if not name:
        name = DEFAULT_INDEX_NAME
    if len(name) > 45:
        name = name[:45].rstrip("-")
    if not name or not name[0].isalnum():
        name = f"a{name}"[:45].rstrip("-")
    if not name[-1].isalnum():
        name = f"{name[:-1]}0"
    return name


def _document_id(
    source_name: str,
    processed_chunks: Sequence[str],
    chunk_method: str,
    index_name: str,
) -> str:
    fingerprint = (
        f"{source_name}\n{chunk_method}\n{index_name}\n{len(processed_chunks)}\n"
        + "\n".join(processed_chunks)
    )
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    return digest[:24]


def _namespace(document_id: str) -> str:
    return f"doc-{document_id}"


def _vector_ids(document_id: str, chunk_count: int) -> List[str]:
    return [f"{document_id}-chunk-{index}" for index in range(chunk_count)]


def _wait_for_index_ready(client, index_name: str):
    deadline = time.time() + INDEX_WAIT_TIMEOUT_SECONDS
    while time.time() < deadline:
        try:
            description = client.describe_index(name=index_name)
        except Exception as exc:
            if _is_not_found_error(exc):
                time.sleep(INDEX_WAIT_INTERVAL_SECONDS)
                continue
            raise
        status = _read_field(description, "status")
        if _read_field(status, "ready"):
            return description
        time.sleep(INDEX_WAIT_INTERVAL_SECONDS)
    raise RuntimeError(
        f"Pinecone index `{index_name}` was not ready within {INDEX_WAIT_TIMEOUT_SECONDS} seconds."
    )


def _error_body_text(exc: Exception) -> str:
    body = getattr(exc, "body", "")
    if isinstance(body, bytes):
        return body.decode("utf-8", errors="ignore")
    return str(body or "")


def _is_already_exists_error(exc: Exception) -> bool:
    if PineconeApiException is not None and isinstance(exc, PineconeApiException):
        if getattr(exc, "status", None) != 409:
            return False
        body_text = _error_body_text(exc).lower()
        return "already_exists" in body_text or "already exists" in body_text
    return False


def _is_not_found_error(exc: Exception) -> bool:
    if PineconeApiException is not None and isinstance(exc, PineconeApiException):
        return getattr(exc, "status", None) == 404
    return False


def _index_client(index_name_override: str | None = None):
    client_cls = _require_pinecone()
    api_key = _require_api_key()
    client = client_cls(api_key=api_key)
    configured_index = index_name_override or os.getenv("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME)
    index_name = _sanitize_index_name(configured_index)
    cloud = os.getenv("PINECONE_CLOUD", DEFAULT_CLOUD).strip() or DEFAULT_CLOUD
    region = os.getenv("PINECONE_REGION", DEFAULT_REGION).strip() or DEFAULT_REGION

    if not client.has_index(index_name):
        try:
            client.create_index(
                name=index_name,
                vector_type="dense",
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
                deletion_protection="disabled",
                tags=INDEX_TAGS,
            )
        except Exception as exc:
            if not _is_already_exists_error(exc):
                raise

    description = _wait_for_index_ready(client, index_name)
    index_host = str(_read_field(description, "host") or "")
    if not index_host:
        raise RuntimeError(f"Pinecone did not return a host for index `{index_name}`.")
    return client.Index(host=index_host), index_name, index_host


def _upsert_chunks(
    index,
    namespace: str,
    vector_ids: Sequence[str],
    display_chunks: Sequence[str],
    processed_chunks: Sequence[str],
    document_id: str,
    source_name: str,
) -> None:
    vectors = []
    embeddings = embed_texts(processed_chunks)
    for source_index, (vector_id, display_chunk, embedding, processed_chunk) in enumerate(
        zip(vector_ids, display_chunks, embeddings, processed_chunks)
    ):
        vectors.append(
            {
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "document_id": document_id,
                    "source_name": source_name,
                    "source_index": source_index,
                    "token_count": len(processed_chunk.split()),
                    "chunk_preview": display_chunk[:500],
                },
            }
        )

    batch_size = 100
    for start in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[start : start + batch_size], namespace=namespace)


def query_index(
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
    query: str,
    top_k: int,
    document_context: DocumentIndexContext,
) -> tuple[List[Dict[str, object]], PineconeIndexInfo]:
    if len(processed_chunks) != len(display_chunks):
        raise RuntimeError("Processed chunks and display chunks must have the same length.")
    if not processed_chunks:
        raise RuntimeError("Cannot build a Pinecone index without chunks.")

    index, index_name, index_host = _index_client(document_context.index_name_override)
    document_id = _document_id(
        document_context.source_name,
        processed_chunks,
        document_context.chunk_method,
        index_name,
    )
    namespace = _namespace(document_id)
    vector_ids = _vector_ids(document_id, len(display_chunks))

    db_path = store_document_chunks(
        document_id=document_id,
        source_name=document_context.source_name,
        namespace=namespace,
        index_name=index_name,
        index_host=index_host,
        raw_length=document_context.raw_length,
        processed_length=document_context.processed_length,
        chunk_method=document_context.chunk_method,
        chunk_size=document_context.chunk_size,
        chunk_overlap=document_context.chunk_overlap,
        semantic_threshold=document_context.semantic_threshold,
        preprocess_trace=document_context.preprocess_trace,
        vector_ids=vector_ids,
        display_chunks=display_chunks,
        processed_chunks=processed_chunks,
    )

    _upsert_chunks(
        index=index,
        namespace=namespace,
        vector_ids=vector_ids,
        display_chunks=display_chunks,
        processed_chunks=processed_chunks,
        document_id=document_id,
        source_name=document_context.source_name,
    )

    response = index.query(
        namespace=namespace,
        vector=embed_text(query),
        top_k=min(top_k, len(processed_chunks)),
        include_values=False,
        include_metadata=True,
    )

    matches = _read_field(response, "matches") or []
    stored_chunks = fetch_chunks(_read_field(match, "id") for match in matches)

    results: List[Dict[str, object]] = []
    for match in matches:
        vector_id = str(_read_field(match, "id") or "")
        metadata = _read_field(match, "metadata") or {}
        chunk_record = stored_chunks.get(vector_id)
        chunk_text = _read_field(metadata, "chunk_preview") or ""
        token_count = int(_read_field(metadata, "token_count") or 0)
        source_index = int(_read_field(metadata, "source_index") or 0)

        if chunk_record is not None:
            chunk_text = chunk_record.chunk
            token_count = chunk_record.token_count
            source_index = chunk_record.source_index

        results.append(
            {
                "chunk": str(chunk_text),
                "score": float(_read_field(match, "score") or 0.0),
                "tokens": token_count,
                "source_index": source_index,
            }
        )

    return results, PineconeIndexInfo(
        index_name=index_name,
        index_host=index_host,
        namespace=namespace,
        document_id=document_id,
        document_count=len(display_chunks),
        db_path=db_path,
    )
