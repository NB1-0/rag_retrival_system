from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Dict, Iterable, List, Sequence


DB_PATH = Path(__file__).resolve().parent.parent / "chunk_store.sqlite3"


@dataclass(frozen=True)
class ChunkRecord:
    vector_id: str
    document_id: str
    source_index: int
    chunk: str
    processed_chunk: str
    token_count: int


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            source_name TEXT NOT NULL,
            namespace TEXT NOT NULL,
            index_name TEXT NOT NULL,
            index_host TEXT NOT NULL,
            raw_length INTEGER NOT NULL,
            processed_length INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL,
            chunk_method TEXT NOT NULL,
            chunk_size INTEGER NOT NULL,
            chunk_overlap INTEGER NOT NULL,
            semantic_threshold REAL NOT NULL,
            preprocess_trace TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chunks (
            vector_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            source_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            processed_chunk TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id
        ON chunks(document_id);

        CREATE INDEX IF NOT EXISTS idx_documents_namespace
        ON documents(namespace);
        """
    )


def store_document_chunks(
    *,
    document_id: str,
    source_name: str,
    namespace: str,
    index_name: str,
    index_host: str,
    raw_length: int,
    processed_length: int,
    chunk_method: str,
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
    preprocess_trace: Sequence[str],
    vector_ids: Sequence[str],
    display_chunks: Sequence[str],
    processed_chunks: Sequence[str],
) -> str:
    if not (
        len(vector_ids) == len(display_chunks) == len(processed_chunks)
    ):
        raise RuntimeError("Chunk storage received mismatched chunk payloads.")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as connection:
        _initialize(connection)
        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                source_name,
                namespace,
                index_name,
                index_host,
                raw_length,
                processed_length,
                chunk_count,
                chunk_method,
                chunk_size,
                chunk_overlap,
                semantic_threshold,
                preprocess_trace,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT(document_id) DO UPDATE SET
                source_name = excluded.source_name,
                namespace = excluded.namespace,
                index_name = excluded.index_name,
                index_host = excluded.index_host,
                raw_length = excluded.raw_length,
                processed_length = excluded.processed_length,
                chunk_count = excluded.chunk_count,
                chunk_method = excluded.chunk_method,
                chunk_size = excluded.chunk_size,
                chunk_overlap = excluded.chunk_overlap,
                semantic_threshold = excluded.semantic_threshold,
                preprocess_trace = excluded.preprocess_trace,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                document_id,
                source_name,
                namespace,
                index_name,
                index_host,
                raw_length,
                processed_length,
                len(display_chunks),
                chunk_method,
                chunk_size,
                chunk_overlap,
                semantic_threshold,
                " | ".join(preprocess_trace),
            ),
        )

        chunk_rows = [
            (
                vector_id,
                document_id,
                source_index,
                chunk_text,
                processed_chunk,
                len(processed_chunk.split()),
            )
            for source_index, (vector_id, chunk_text, processed_chunk) in enumerate(
                zip(vector_ids, display_chunks, processed_chunks)
            )
        ]
        connection.executemany(
            """
            INSERT INTO chunks (
                vector_id,
                document_id,
                source_index,
                chunk_text,
                processed_chunk,
                token_count,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT(vector_id) DO UPDATE SET
                document_id = excluded.document_id,
                source_index = excluded.source_index,
                chunk_text = excluded.chunk_text,
                processed_chunk = excluded.processed_chunk,
                token_count = excluded.token_count,
                updated_at = CURRENT_TIMESTAMP
            """,
            chunk_rows,
        )
    return str(DB_PATH)


def fetch_chunks(vector_ids: Iterable[str]) -> Dict[str, ChunkRecord]:
    ordered_ids: List[str] = [value for value in vector_ids if value]
    if not ordered_ids:
        return {}

    placeholders = ", ".join("?" for _ in ordered_ids)
    with _connect() as connection:
        _initialize(connection)
        rows = connection.execute(
            f"""
            SELECT
                vector_id,
                document_id,
                source_index,
                chunk_text,
                processed_chunk,
                token_count
            FROM chunks
            WHERE vector_id IN ({placeholders})
            """,
            ordered_ids,
        ).fetchall()

    records: Dict[str, ChunkRecord] = {}
    for row in rows:
        records[str(row["vector_id"])] = ChunkRecord(
            vector_id=str(row["vector_id"]),
            document_id=str(row["document_id"]),
            source_index=int(row["source_index"]),
            chunk=str(row["chunk_text"]),
            processed_chunk=str(row["processed_chunk"]),
            token_count=int(row["token_count"]),
        )
    return records
