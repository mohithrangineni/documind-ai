"""Semantic-ish chunking: 1000 chars, 200 overlap by default.

Strategy: split into paragraphs, then sentences, then pack sentences
into chunks up to ``chunk_size``. A single over-long sentence is hard-split
with ``chunk_overlap`` characters of overlap so no context is lost at a
boundary. Chunk boundaries therefore fall on sentence ends where possible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"\S+")


@dataclass
class Chunk:
    text: str
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int


def _sentences(text: str) -> list[str]:
    parts = _SENTENCE_RE.split(text.strip())
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if part:
            out.append(part)
    return out or ([text.strip()] if text.strip() else [])


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    """Character-window split with overlap, for over-long text."""
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    pieces: list[str] = []
    start = 0
    while start < len(text):
        pieces.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return pieces


def chunk_text(
    text: str,
    doc_id: str,
    doc_name: str,
    page_number: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk one page of text. Returns chunks with stable chunk_ids."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if not text or not text.strip():
        return []

    # Paragraph-first: keep paragraphs together when they fit.
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        sentences.extend(_sentences(para))

    chunks_text: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                chunks_text.append(current)
                current = ""
            chunks_text.extend(_hard_split(sentence, chunk_size, chunk_overlap))
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > chunk_size and current:
            chunks_text.append(current)
            # Overlap: carry the tail of the previous chunk forward.
            current = sentence
            if chunk_overlap and len(chunks_text[-1]) > chunk_overlap:
                tail = chunks_text[-1][-chunk_overlap:]
                # Only carry a clean tail (from a sentence boundary if possible).
                cut = tail.find(". ")
                current = (tail[cut + 2 :] + " " + sentence).strip() if cut != -1 else sentence
        else:
            current = candidate
    if current:
        chunks_text.append(current)

    return [
        Chunk(
            text=t,
            chunk_id=f"{doc_id}-p{page_number}-c{i}",
            doc_id=doc_id,
            doc_name=doc_name,
            page_number=page_number,
            chunk_index=i,
        )
        for i, t in enumerate(chunks_text)
    ]
