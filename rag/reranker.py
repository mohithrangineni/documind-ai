"""Cross-encoder reranking: top-15 candidates -> top-5.

Real model: cross-encoder/ms-marco-MiniLM-L-6-v2 (sentence-transformers),
loaded lazily. Offline fallback: lexical overlap between query and chunk
(query-term coverage + BM25-style count), which still demotes
keyword-mismatched chunks and is deterministic for tests/evaluation.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {"what", "when", "where", "which", "who", "how", "does", "do", "is",
         "are", "the", "and", "for", "with", "from", "about", "this", "that",
         "summarize", "summarise", "tell", "give", "list", "find", "show"}


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 top_k: int = 5, use_fallback: bool | None = None) -> None:
        self.model_name = model_name
        self.top_k = top_k
        self._force_fallback = bool(use_fallback)
        self._model = None
        self.using_fallback = bool(use_fallback)

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        except Exception as exc:
            logger.warning("Cross-encoder unavailable (%s); using lexical reranking.", exc)
            self.using_fallback = True
            self._model = None
        return self._model

    @staticmethod
    def _lexical_score(query: str, text: str) -> float:
        q = {t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOP}
        if not q:
            q = set(_TOKEN_RE.findall(query.lower()))
        if not q:
            return 0.0
        hay = _TOKEN_RE.findall(text.lower())
        hits = sum(1 for t in hay if t in q)
        coverage = len({t for t in hay if t in q}) / len(q)
        return coverage * 0.7 + min(hits / 20.0, 1.0) * 0.3

    def rerank(self, query: str, candidates: list[dict], top_k: int | None = None) -> list[dict]:
        top_k = top_k or self.top_k
        if not candidates:
            return []
        if not self._force_fallback:
            model = self._load()
            if model is not None:
                pairs = [(query, c["text"]) for c in candidates]
                scores = model.predict(pairs)
                ranked = sorted(
                    ({**c, "rerank_score": float(s)} for c, s in zip(candidates, scores)),
                    key=lambda d: d["rerank_score"], reverse=True,
                )
                return ranked[:top_k]
        ranked = sorted(
            ({**c, "rerank_score": self._lexical_score(query, c["text"])} for c in candidates),
            key=lambda d: (d["rerank_score"], d.get("score", 0.0)), reverse=True,
        )
        return ranked[:top_k]
