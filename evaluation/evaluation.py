"""Lightweight RAG evaluation -- no RAGAS / API key required.

Metrics (all computed from the QA dataset, retrieved context and the
answer actually produced):
- faithfulness: share of answer content-words that appear in the
  retrieved context (answer grounded in retrieved evidence).
- answer relevancy: token F1 between the answer and the expected answer.
- context precision: share of the top-5 retrieved chunks that contain
  at least one expected keyword (or come from the expected document).
- context recall: share of expected keywords present anywhere in the
  retrieved context; also 1.0 when the expected page is retrieved.
- Recall@5: 1 if a chunk from the expected document+page is in top 5.
- latency: seconds per question (wall clock, end to end).
- cost: estimated OpenAI gpt-4o-mini cost for the prompt+answer
  (chars/4 tokens, $0.15/1M input, $0.60/1M output). $0.00 when the
  offline extractive LLM is used -- the estimate is what the same
  prompt would cost on OpenAI.

Optional: RAGAS (``pip install ragas``) gives the same metrics with an
LLM judge; see README. This script is the no-key baseline so evaluation
runs in CI.

Run:  python -m evaluation.evaluation
Writes: evaluation/results.json and prints a baseline-vs-advanced table.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ROOT))

from backend.service import DocuMindService
from rag.rag_chain import ExtractiveLLM

_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "for", "is", "was",
         "were", "are", "with", "by", "on", "at", "it", "its", "this", "that",
         "what", "how", "many", "much", "does", "do", "did"}
_TOKEN_RE = re.compile(r"[a-z0-9%$.,]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1}


def _f1(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 2 * inter / (len(a) + len(b))


def evaluate_question(service: DocuMindService, item: dict, mode: str) -> dict:
    """mode: 'baseline' (vector-only, no rerank) or 'advanced' (hybrid+rerank)."""
    q = item["question"]
    expected_kw = set(k.lower() for k in item.get("expected_keywords", []))
    started = time.time()
    if mode == "baseline":
        # Vector-only: temporarily force vector weight to 1.0 and skip reranking.
        orig_w = service.retriever.vector_weight
        service.retriever.vector_weight = 1.0
        candidates = service.retriever.retrieve(q, k=15)
        top = candidates[:5]
        service.retriever.vector_weight = orig_w
        context = "\n\n".join(c["text"] for c in top)
        answer = ExtractiveLLM()(f"Context:\n{context}\n\nQuestion: {q}\nAnswer:")
        sources = top
    else:
        result = service.rag_chain.ask(q)
        answer, sources = result["answer"], result["sources"]
        # Re-fetch chunk texts for the cited chunks to score context.
        context = "\n\n".join(
            next((t for t, m in zip(service._all_texts, service._all_metadatas)
                  if m.get("chunk_id") == s["chunk_id"]), "")
            for s in sources
        )
        top = [{"metadata": {"doc_id": s["document_id"], "doc_name": s["document_name"],
                             "page_number": s["page_number"], "chunk_id": s["chunk_id"]},
                "text": next((t for t, m in zip(service._all_texts, service._all_metadatas)
                              if m.get("chunk_id") == s["chunk_id"]), "")}
               for s in sources]
    latency = time.time() - started

    ctx_tokens = _tokens(context)
    ans_tokens = _tokens(answer)
    exp_tokens = _tokens(item.get("expected_answer", ""))
    # Faithfulness: answer words supported by retrieved context.
    faithfulness = len(ans_tokens & ctx_tokens) / len(ans_tokens) if ans_tokens else 0.0
    relevancy = _f1(ans_tokens, exp_tokens)
    # Context precision / recall against expected keywords + expected doc/page.
    hits = 0
    for c in top:
        text = c.get("text", "").lower()
        meta = c.get("metadata", {})
        if any(k in text for k in expected_kw) or meta.get("doc_name") == item.get("expected_doc"):
            hits += 1
    precision = hits / len(top) if top else 0.0
    covered = sum(1 for k in expected_kw if k in context.lower())
    recall_kw = covered / len(expected_kw) if expected_kw else 0.0
    expected_page_hit = any(
        c.get("metadata", {}).get("doc_name") == item.get("expected_doc")
        and int(c.get("metadata", {}).get("page_number") or 0) == int(item.get("expected_page") or 0)
        for c in top
    )
    recall = max(recall_kw, 1.0 if expected_page_hit else 0.0) if expected_kw else (1.0 if expected_page_hit else 0.0)
    # Estimated OpenAI cost for this prompt (what it *would* cost).
    prompt_tokens = len(context) / 4 + len(q) / 4
    answer_tokens = len(answer) / 4
    cost = prompt_tokens / 1_000_000 * 0.15 + answer_tokens / 1_000_000 * 0.60
    return {
        "question": q, "mode": mode, "answer": answer,
        "faithfulness": round(faithfulness, 3), "answer_relevancy": round(relevancy, 3),
        "context_precision": round(precision, 3), "context_recall": round(recall, 3),
        "recall_at_5": 1 if expected_page_hit else 0,
        "latency_seconds": round(latency, 3),
        "estimated_cost_usd_openai": round(cost, 6),
    }


def run(dataset_path: Path | None = None, output_path: Path | None = None) -> dict:
    dataset_path = dataset_path or ROOT / "evaluation" / "qa_dataset.json"
    items = json.loads(dataset_path.read_text())
    service = DocuMindService(
        persist_directory=str(ROOT / "chroma_db_eval"),
        data_dir=str(ROOT / "data"),
        use_fallback_embeddings=True, use_fallback_reranker=True,
        llm=ExtractiveLLM(),
    )
    for pdf in sorted((ROOT / "data").glob("*.pdf")):
        service.ingest_pdf(pdf)
    print(f"Indexed {len(service.documents)} docs, {service.vector_store.count()} chunks "
          f"(offline fallback embeddings + extractive LLM)")

    per_question = []
    for item in items:
        for mode in ("baseline", "advanced"):
            per_question.append(evaluate_question(service, item, mode))

    def _agg(mode: str) -> dict:
        rows = [r for r in per_question if r["mode"] == mode]
        keys = ["faithfulness", "answer_relevancy", "context_precision",
                "context_recall", "recall_at_5", "latency_seconds", "estimated_cost_usd_openai"]
        return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys} | {"n": len(rows)}

    results = {
        "n_questions": len(items),
        "mode": "offline fallback embeddings + extractive LLM (no OpenAI key, no model downloads)",
        "baseline_vector_only_no_rerank": _agg("baseline"),
        "advanced_hybrid_plus_rerank": _agg("advanced"),
        "per_question": per_question,
    }
    output_path = output_path or ROOT / "evaluation" / "results.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {output_path}")
    print("\n| Metric | Baseline (vector-only) | Advanced (hybrid + rerank) |")
    print("|---|---|---|")
    for k in ["faithfulness", "answer_relevancy", "context_precision", "context_recall",
              "recall_at_5", "latency_seconds", "estimated_cost_usd_openai"]:
        b, a = results["baseline_vector_only_no_rerank"][k], results["advanced_hybrid_plus_rerank"][k]
        print(f"| {k} | {b} | {a} |")
    return results


if __name__ == "__main__":
    run()
