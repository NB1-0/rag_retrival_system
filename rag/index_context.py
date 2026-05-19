from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class DocumentIndexContext:
    source_name: str
    raw_length: int
    processed_length: int
    chunk_method: str
    chunk_size: int
    chunk_overlap: int
    semantic_threshold: float
    preprocess_trace: Sequence[str]
    index_name_override: str | None = None
