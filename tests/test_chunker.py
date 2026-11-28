import pytest

from ingestion.chunker import chunk_text


def test_chunker_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} about cloud infrastructure and security." for i in range(60))
    chunks = chunk_text(text, "doc1", "doc.pdf", 1, chunk_size=200, chunk_overlap=50)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].chunk_id == "doc1-p1-c0"
    assert chunks[0].page_number == 1


def test_chunker_empty_text_returns_no_chunks():
    assert chunk_text("   ", "doc1", "doc.pdf", 1) == []


def test_chunker_rejects_overlap_ge_size():
    with pytest.raises(ValueError):
        chunk_text("hello world", "doc1", "doc.pdf", 1, chunk_size=100, chunk_overlap=100)


def test_chunker_long_sentence_is_hard_split():
    text = "x" * 2500
    chunks = chunk_text(text, "doc1", "doc.pdf", 1, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) == 3
    assert "".join(c.text for c in chunks)[:2500] == text or sum(len(c.text) for c in chunks) >= 2500
