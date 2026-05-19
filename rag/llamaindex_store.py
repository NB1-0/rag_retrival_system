from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

from rag.index_context import DocumentIndexContext

try:
    from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
    from llama_index.core.schema import TextNode
except ImportError:  # pragma: no cover - optional dependency at runtime.
    Settings = None
    StorageContext = None
    VectorStoreIndex = None
    load_index_from_storage = None
    TextNode = None

try:
    from llama_index.embeddings.openai import OpenAIEmbedding
except ImportError:  # pragma: no cover - optional dependency at runtime.
    OpenAIEmbedding = None


PERSIST_DIRECTORY = Path(__file__).resolve().parent.parent / "llamaindex_storage"
MANIFEST_FILENAME = "manifest.json"
DEFAULT_EMBED_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class LlamaIndexInfo:
    persist_path: str
    document_count: int
    index_id: str
    embedding_name: str


def _require_llamaindex():
    if (
        Settings is None
        or StorageContext is None
        or VectorStoreIndex is None
        or load_index_from_storage is None
        or TextNode is None
        or OpenAIEmbedding is None
    ):
        raise RuntimeError(
            "LlamaIndex support is not installed. Run `pip install -r requirements.txt` and retry."
        )


def _require_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Set `OPENAI_API_KEY` to enable LlamaIndex indexing and retrieval."
        )
    return api_key


def _embed_model_name() -> str:
    return os.getenv("LLAMAINDEX_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL


def _index_id(
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
    document_context: DocumentIndexContext,
) -> str:
    fingerprint = (
        f"{document_context.source_name}\n"
        f"{document_context.chunk_method}\n"
        f"{document_context.chunk_size}\n"
        f"{document_context.chunk_overlap}\n"
        f"{document_context.semantic_threshold}\n"
        f"{len(processed_chunks)}\n"
        + "\n".join(processed_chunks)
        + "\n---display---\n"
        + "\n".join(display_chunks)
    )
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:24]
    return f"keyword-ret-sys-{digest}"


def _persist_path(index_id: str) -> Path:
    return PERSIST_DIRECTORY / index_id


def _manifest_path(persist_path: Path) -> Path:
    return persist_path / MANIFEST_FILENAME


def _build_manifest(
    node_ids: Sequence[str],
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
) -> List[Dict[str, object]]:
    return [
        {
            "node_id": node_id,
            "processed_chunk": processed_chunk,
            "display_chunk": display_chunk,
            "token_count": len(processed_chunk.split()),
            "source_index": source_index,
        }
        for source_index, (node_id, processed_chunk, display_chunk) in enumerate(
            zip(node_ids, processed_chunks, display_chunks)
        )
    ]


def _write_manifest(persist_path: Path, manifest: Sequence[Dict[str, object]]) -> None:
    _manifest_path(persist_path).write_text(
        json.dumps(list(manifest), ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


def _read_manifest(persist_path: Path) -> Dict[str, Dict[str, object]]:
    raw = _manifest_path(persist_path).read_text(encoding="utf-8")
    rows = json.loads(raw)
    return {str(row["node_id"]): dict(row) for row in rows}


@contextmanager
def _use_embed_model() -> Iterator[str]:
    _require_llamaindex()
    api_key = _require_api_key()
    model_name = _embed_model_name()
    previous_embed_model = getattr(Settings, "embed_model", None)
    Settings.embed_model = OpenAIEmbedding(model=model_name, api_key=api_key)
    try:
        yield model_name
    finally:
        Settings.embed_model = previous_embed_model


def _node_ids(index_id: str, chunk_count: int) -> List[str]:
    return [f"{index_id}-chunk-{index}" for index in range(chunk_count)]


def _build_nodes(processed_chunks: Sequence[str], node_ids: Sequence[str]) -> List[TextNode]:
    return [
        TextNode(text=chunk, id_=node_id)
        for chunk, node_id in zip(processed_chunks, node_ids)
    ]


def _load_or_build_index(
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
    document_context: DocumentIndexContext,
) -> tuple[object, Dict[str, Dict[str, object]], LlamaIndexInfo]:
    if len(processed_chunks) != len(display_chunks):
        raise RuntimeError("Processed chunks and display chunks must have the same length.")
    if not processed_chunks:
        raise RuntimeError("Cannot build a LlamaIndex index without chunks.")

    PERSIST_DIRECTORY.mkdir(parents=True, exist_ok=True)
    index_id = _index_id(processed_chunks, display_chunks, document_context)
    persist_path = _persist_path(index_id)
    persist_path.mkdir(parents=True, exist_ok=True)

    manifest_map: Dict[str, Dict[str, object]] = {}
    manifest_file = _manifest_path(persist_path)
    with _use_embed_model() as model_name:
        if manifest_file.exists():
            try:
                storage_context = StorageContext.from_defaults(persist_dir=str(persist_path))
                index = load_index_from_storage(storage_context)
                manifest_map = _read_manifest(persist_path)
                return index, manifest_map, LlamaIndexInfo(
                    persist_path=str(persist_path),
                    document_count=len(manifest_map),
                    index_id=index_id,
                    embedding_name=model_name,
                )
            except Exception:
                manifest_map = {}

        node_ids = _node_ids(index_id, len(processed_chunks))
        manifest = _build_manifest(node_ids, processed_chunks, display_chunks)
        nodes = _build_nodes(processed_chunks, node_ids)
        try:
            index = VectorStoreIndex(nodes)
            index.storage_context.persist(persist_dir=str(persist_path))
        except Exception as exc:
            raise RuntimeError(
                "LlamaIndex failed while creating the persisted vector index. "
                "Check `OPENAI_API_KEY` and your network access, then retry."
            ) from exc

        _write_manifest(persist_path, manifest)
        manifest_map = {str(row["node_id"]): dict(row) for row in manifest}
        return index, manifest_map, LlamaIndexInfo(
            persist_path=str(persist_path),
            document_count=len(manifest_map),
            index_id=index_id,
            embedding_name=model_name,
        )


def _node_id(result) -> str:
    node = getattr(result, "node", result)
    for attr_name in ("node_id", "id_"):
        value = getattr(node, attr_name, None)
        if value:
            return str(value)
    return ""


def _node_text(result) -> str:
    node = getattr(result, "node", result)
    text = getattr(node, "text", None)
    if text:
        return str(text)
    get_text = getattr(node, "get_text", None)
    if callable(get_text):
        return str(get_text())
    return str(node)


def query_index(
    processed_chunks: Sequence[str],
    display_chunks: Sequence[str],
    query: str,
    top_k: int,
    document_context: DocumentIndexContext,
) -> tuple[List[Dict[str, object]], LlamaIndexInfo]:
    index, manifest_map, index_info = _load_or_build_index(
        processed_chunks=processed_chunks,
        display_chunks=display_chunks,
        document_context=document_context,
    )

    try:
        retriever = index.as_retriever(similarity_top_k=min(top_k, len(processed_chunks)))
        matches = retriever.retrieve(query)
    except Exception as exc:
        raise RuntimeError(
            "LlamaIndex failed while querying the persisted vector index. "
            "Check `OPENAI_API_KEY` and your network access, then retry."
        ) from exc

    results: List[Dict[str, object]] = []
    for match in matches:
        node_id = _node_id(match)
        row = manifest_map.get(node_id, {})
        processed_chunk = str(row.get("processed_chunk") or _node_text(match))
        display_chunk = str(row.get("display_chunk") or processed_chunk)
        token_count = int(row.get("token_count") or len(processed_chunk.split()))
        source_index = int(row.get("source_index") or 0)

        results.append(
            {
                "chunk": display_chunk,
                "score": float(getattr(match, "score", 0.0) or 0.0),
                "tokens": token_count,
                "source_index": source_index,
            }
        )

    return results, index_info
