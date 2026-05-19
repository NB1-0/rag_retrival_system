from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:  # pragma: no cover - exercised in runtime environments without chromadb.
    chromadb = None
    Settings = None

try:
    import posthog
except ImportError:  # pragma: no cover - chromadb installs posthog, but keep this optional.
    posthog = None

from rag.embeddings import EMBEDDING_NAME, embed_text, embed_texts


PERSIST_DIRECTORY = Path(__file__).resolve().parent.parent / "chroma_db"


@dataclass(frozen=True)
class ChromaIndexInfo:
    collection_name: str
    document_count: int
    persist_path: str
    embedding_name: str = EMBEDDING_NAME


def _require_chroma():
    if chromadb is None:
        raise RuntimeError(
            "ChromaDB is not installed. Run `pip install -r requirements.txt` and retry."
        )
    return chromadb


def _persistent_client(path: Path):
    chroma_client = _require_chroma()
    # Chroma 0.5.x can log noisy PostHog errors with newer posthog releases.
    if posthog is not None:
        posthog.disabled = True
        posthog.capture = lambda *args, **kwargs: None
    settings = Settings(anonymized_telemetry=False) if Settings is not None else None
    if settings is None:
        return chroma_client.PersistentClient(path=str(path))
    return chroma_client.PersistentClient(path=str(path), settings=settings)


def _collection_name(chunks: Sequence[str]) -> str:
    joined = "\n".join(chunks)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:20]
    return f"keyword-lab-{digest}"


def _build_metadatas(processed_chunks: Sequence[str]) -> List[Dict[str, int]]:
    return [
        {
            "source_index": index,
            "token_count": len(chunk.split()),
        }
        for index, chunk in enumerate(processed_chunks)
    ]


def build_or_load_collection(
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
) -> ChromaIndexInfo:
    if len(processed_chunks) != len(display_chunks):
        raise RuntimeError("Processed chunks and display chunks must have the same length.")
    if not processed_chunks:
        raise RuntimeError("Cannot build a Chroma collection without chunks.")

    PERSIST_DIRECTORY.mkdir(parents=True, exist_ok=True)
    client = _persistent_client(PERSIST_DIRECTORY)
    collection_name = _collection_name(processed_chunks)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_name": EMBEDDING_NAME,
        },
    )

    ids = [f"chunk-{index}" for index in range(len(display_chunks))]
    collection.upsert(
        ids=ids,
        documents=list(display_chunks),
        embeddings=embed_texts(processed_chunks),
        metadatas=_build_metadatas(processed_chunks),
    )
    return ChromaIndexInfo(
        collection_name=collection_name,
        document_count=collection.count(),
        persist_path=str(PERSIST_DIRECTORY),
    )


def query_collection(
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
    query: str,
    top_k: int,
) -> tuple[List[Dict[str, object]], ChromaIndexInfo]:
    index_info = build_or_load_collection(processed_chunks, display_chunks)
    client = _persistent_client(Path(index_info.persist_path))
    collection = client.get_collection(name=index_info.collection_name)
    response = collection.query(
        query_embeddings=[embed_text(query)],
        n_results=min(top_k, len(processed_chunks)),
        include=["documents", "metadatas", "distances"],
    )

    documents = response.get("documents", [[]])[0]
    metadatas = response.get("metadatas", [[]])[0]
    distances = response.get("distances", [[]])[0]

    results: List[Dict[str, object]] = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        score = max(0.0, 1.0 - float(distance))
        token_count = int(metadata.get("token_count", len(str(document).split())))
        source_index = int(metadata.get("source_index", 0))
        results.append(
            {
                "chunk": document,
                "score": score,
                "tokens": token_count,
                "source_index": source_index,
            }
        )
    return results, index_info
