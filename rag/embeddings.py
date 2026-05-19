from __future__ import annotations

from collections import Counter
import hashlib
import math
from typing import List, Sequence


EMBEDDING_DIMENSION = 384
EMBEDDING_NAME = "hash-embedding-v1"


def _bucket_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSION


def _bucket_sign(token: str) -> float:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
    return 1.0 if digest[4] % 2 == 0 else -1.0


def embed_text(text: str) -> List[float]:
    tokens = text.split()
    if not tokens:
        return [0.0] * EMBEDDING_DIMENSION

    vector = [0.0] * EMBEDDING_DIMENSION
    frequencies = Counter(tokens)
    for token, count in frequencies.items():
        vector[_bucket_index(token)] += (1.0 + math.log(count)) * _bucket_sign(token)

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def embed_texts(texts: Sequence[str]) -> List[List[float]]:
    return [embed_text(text) for text in texts]
