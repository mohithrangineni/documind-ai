"""Source citations: every answer carries doc name + page + chunk id."""
from __future__ import annotations


def build_sources(chunks: list[dict]) -> list[dict]:
    """Deduplicate chunks into a clean source list for the API / UI."""
    seen: set[str] = set()
    sources: list[dict] = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        chunk_id = meta.get("chunk_id") or chunk.get("chunk_id") or ""
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        sources.append({
            "document_id": meta.get("doc_id", ""),
            "document_name": meta.get("doc_name", "unknown"),
            "page_number": int(meta.get("page_number", 0) or 0),
            "chunk_id": chunk_id,
            "score": round(float(chunk.get("rerank_score", chunk.get("score", 0.0))), 4),
            "excerpt": (chunk.get("text", "")[:300] + "…") if len(chunk.get("text", "")) > 300 else chunk.get("text", ""),
        })
    return sources


def format_citations(sources: list[dict]) -> str:
    """Human-readable citation block, e.g. '[1] cloud-policy.pdf, p.2'."""
    lines = []
    for i, src in enumerate(sources, start=1):
        lines.append(f"[{i}] {src['document_name']}, p.{src['page_number']} (chunk {src['chunk_id']})")
    return "\n".join(lines)
