from rag.citation_handler import build_sources, format_citations


def _chunk(chunk_id, doc="policy.pdf", page=2):
    return {"text": "x " * 100, "metadata": {"doc_id": "d1", "doc_name": doc,
            "page_number": page, "chunk_id": chunk_id}, "score": 0.8}


def test_build_sources_dedupes_and_keeps_page():
    sources = build_sources([_chunk("c1"), _chunk("c1"), _chunk("c2", page=3)])
    assert len(sources) == 2
    assert sources[0]["document_name"] == "policy.pdf"
    assert sources[0]["page_number"] == 2
    assert sources[1]["page_number"] == 3


def test_format_citations_readable():
    sources = build_sources([_chunk("c1")])
    assert format_citations(sources) == "[1] policy.pdf, p.2 (chunk c1)"
