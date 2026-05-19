from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Dict, List, Optional

from rag.chroma_store import query_collection
from rag.index_context import DocumentIndexContext
from rag.llamaindex_store import query_index as query_llamaindex
from rag.pinecone_store import query_index as query_pinecone


@dataclass(frozen=True)
class RetrievalResponse:
    items: List[Dict[str, object]]
    backend: Dict[str, object]


def _cosine_similarity(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    norm_a = math.sqrt(sum(weight * weight for weight in a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _build_idf(docs_tokens: List[List[str]]) -> Dict[str, float]:
    doc_count = len(docs_tokens)
    df = Counter()
    for tokens in docs_tokens:
        for term in set(tokens):
            df[term] += 1
    idf = {
        term: math.log((doc_count + 1) / (freq + 1)) + 1
        for term, freq in df.items()
    }
    return idf


def _vectorize(tokens: List[str], idf: Dict[str, float] | None) -> Dict[str, float]:
    tf = Counter(tokens)
    if not idf:
        return {term: float(freq) for term, freq in tf.items()}
    return {term: float(freq) * idf.get(term, 0.0) for term, freq in tf.items()}


def _bm25_scores(
    docs_tokens: List[List[str]],
    query_tokens: List[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    doc_count = len(docs_tokens)
    df = Counter()
    total_len = 0
    for tokens in docs_tokens:
        total_len += len(tokens)
        for term in set(tokens):
            df[term] += 1
    avg_len = total_len / doc_count if doc_count else 0
    idf = {
        term: math.log((doc_count - freq + 0.5) / (freq + 0.5) + 1)
        for term, freq in df.items()
    }

    scores = []
    for tokens in docs_tokens:
        doc_len = len(tokens)
        tf = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            freq = tf[term]
            denom = freq + k1 * (1 - b + b * doc_len / avg_len) if avg_len else freq + k1
            score += idf.get(term, 0.0) * (freq * (k1 + 1) / denom)
        scores.append(score)
    return scores


def retrieve_top_k(
    chunks: List[str],
    query: str,
    method: str,
    top_k: int,
    display_chunks: Optional[List[str]] = None,
    document_context: Optional[DocumentIndexContext] = None,
) -> RetrievalResponse:
    if not chunks:
        return RetrievalResponse(items=[], backend={"label": "No chunks available"})
    docs_tokens = [chunk.split() for chunk in chunks]
    query_tokens = query.split()

    method = (method or "tfidf").lower()
    if method == "chroma":
        documents = display_chunks if display_chunks and len(display_chunks) == len(chunks) else chunks
        results, index_info = query_collection(chunks, documents, query, top_k)
        return RetrievalResponse(
            items=results,
            backend={
                "label": "ChromaDB persistent vector index",
                "collection_name": index_info.collection_name,
                "document_count": index_info.document_count,
                "persist_path": index_info.persist_path,
                "embedding_name": index_info.embedding_name,
            },
        )
    if method == "pinecone":
        documents = display_chunks if display_chunks and len(display_chunks) == len(chunks) else chunks
        if document_context is None:
            raise RuntimeError("Pinecone retrieval requires document indexing context.")
        results, index_info = query_pinecone(
            processed_chunks=chunks,
            display_chunks=documents,
            query=query,
            top_k=top_k,
            document_context=document_context,
        )
        return RetrievalResponse(
            items=results,
            backend={
                "label": "Pinecone vector index + SQLite chunk catalog",
                "index_name": index_info.index_name,
                "index_host": index_info.index_host,
                "namespace": index_info.namespace,
                "document_id": index_info.document_id,
                "document_count": index_info.document_count,
                "db_path": index_info.db_path,
                "embedding_name": index_info.embedding_name,
            },
        )
    if method == "llamaindex":
        documents = display_chunks if display_chunks and len(display_chunks) == len(chunks) else chunks
        if document_context is None:
            raise RuntimeError("LlamaIndex retrieval requires document indexing context.")
        results, index_info = query_llamaindex(
            processed_chunks=chunks,
            display_chunks=documents,
            query=query,
            top_k=top_k,
            document_context=document_context,
        )
        return RetrievalResponse(
            items=results,
            backend={
                "label": "LlamaIndex persisted vector index",
                "persist_path": index_info.persist_path,
                "document_count": index_info.document_count,
                "index_id": index_info.index_id,
                "embedding_name": index_info.embedding_name,
            },
        )
    if method == "bm25":
        scores = _bm25_scores(docs_tokens, query_tokens)
    else:
        use_idf = method == "tfidf"
        idf = _build_idf(docs_tokens) if use_idf else None
        query_vec = _vectorize(query_tokens, idf)
        scores = []
        for tokens in docs_tokens:
            doc_vec = _vectorize(tokens, idf)
            scores.append(_cosine_similarity(query_vec, doc_vec))

    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    results = []
    for idx, score in ranked[:top_k]:
        chunk_text = chunks[idx]
        if display_chunks and len(display_chunks) == len(chunks):
            chunk_text = display_chunks[idx]
        results.append(
            {
                "chunk": chunk_text,
                "score": float(score),
                "tokens": len(docs_tokens[idx]),
                "source_index": idx,
            }
        )
    return RetrievalResponse(
        items=results,
        backend={
            "label": "In-memory lexical scorer",
            "document_count": len(chunks),
        },
    )
