from __future__ import annotations

from collections import Counter
import math
import re
from typing import List


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
PARAGRAPH_RE = re.compile(r"\n\s*\n+")


def _tokens(text: str) -> List[str]:
    return text.split()


def _cosine_similarity(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(term, 0) for term, val in a.items())
    norm_a = math.sqrt(sum(val * val for val in a.values()))
    norm_b = math.sqrt(sum(val * val for val in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def fixed_size_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    tokens = _tokens(text)
    if not tokens:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(tokens), step):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        if chunk_tokens:
            chunks.append(" ".join(chunk_tokens))
        if end >= len(tokens):
            break
    return chunks


def sentence_chunks(text: str, chunk_size: int) -> List[str]:
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
    chunks = []
    current: List[str] = []
    count = 0
    for sentence in sentences:
        sent_tokens = _tokens(sentence)
        if count + len(sent_tokens) > chunk_size and current:
            chunks.append(" ".join(current))
            current = []
            count = 0
        current.append(sentence)
        count += len(sent_tokens)
    if current:
        chunks.append(" ".join(current))
    return chunks


def paragraph_chunks(text: str, chunk_size: int) -> List[str]:
    paragraphs = [p.strip() for p in PARAGRAPH_RE.split(text) if p.strip()]
    chunks = []
    current: List[str] = []
    count = 0
    for para in paragraphs:
        para_tokens = _tokens(para)
        if count + len(para_tokens) > chunk_size and current:
            chunks.append(" ".join(current))
            current = []
            count = 0
        current.append(para)
        count += len(para_tokens)
    if current:
        chunks.append(" ".join(current))
    return chunks


def recursive_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    chunks: List[str] = []
    paragraphs = [p.strip() for p in PARAGRAPH_RE.split(text) if p.strip()]
    for para in paragraphs:
        if len(_tokens(para)) <= chunk_size:
            chunks.append(para)
            continue
        sentences = sentence_chunks(para, chunk_size)
        for sentence_group in sentences:
            if len(_tokens(sentence_group)) <= chunk_size:
                chunks.append(sentence_group)
            else:
                chunks.extend(fixed_size_chunks(sentence_group, chunk_size, overlap))
    return chunks


def semantic_chunks(text: str, chunk_size: int, similarity_threshold: float) -> List[str]:
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
    if not sentences:
        return []
    sentence_tokens = [_tokens(sentence) for sentence in sentences]
    sentence_vecs = [Counter(tokens) for tokens in sentence_tokens]

    chunks: List[str] = []
    current = [sentences[0]]
    current_len = len(sentence_tokens[0])
    last_vec = sentence_vecs[0]

    for idx in range(1, len(sentences)):
        next_len = len(sentence_tokens[idx])
        similarity = _cosine_similarity(last_vec, sentence_vecs[idx])
        if similarity < similarity_threshold or current_len + next_len > chunk_size:
            chunks.append(" ".join(current))
            current = [sentences[idx]]
            current_len = next_len
        else:
            current.append(sentences[idx])
            current_len += next_len
        last_vec = sentence_vecs[idx]

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_text(
    text: str,
    method: str,
    chunk_size: int,
    chunk_overlap: int,
    similarity_threshold: float,
) -> List[str]:
    method = method.lower()
    if method == "fixed":
        return fixed_size_chunks(text, chunk_size, chunk_overlap)
    if method == "sentence":
        return sentence_chunks(text, chunk_size)
    if method == "paragraph":
        return paragraph_chunks(text, chunk_size)
    if method == "recursive":
        return recursive_chunks(text, chunk_size, chunk_overlap)
    if method == "semantic":
        return semantic_chunks(text, chunk_size, similarity_threshold)
    return fixed_size_chunks(text, chunk_size, chunk_overlap)
