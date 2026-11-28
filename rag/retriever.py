"""Hybrid retrieval: vector (semantic) + BM25 (keyword), fused.

Retrieves the top ``k_retrieve`` (default 15) candidates, then the
reranker narrows them to the top 5. Scores are min-max normalised per
leg and fused 0.7 * vector + 0.3 * BM25. Metadata filtering restricts
results to selected documents.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Small self-contained BM25 (k1=1.5, b=0.75).

    Uses rank_bm25 when installed; this implementation keeps retrieval
    working offline / in tests without the extra dependency.
    """

    def __init__(self, docs: list[str]) -> None:
        self.docs = [_tokens(d) for d in docs]
        self.n = len(self.docs) or 1
        self.avgdl = sum(len(d) for d in self.docs) / self.n
        self.df: Counter[str] = Counter()
        for tokens in self.docs:
            for t in set(tokens):
                self.df[t] += 1
        self.idf = {
            t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for t, df in self.df.items()
        }

    def scores(self, query: str) -> list[float]:
        q = _tokens(query)
        out: list[float] = []
        for tokens in self.docs:
            tf = Counter(tokens)
            dl = len(tokens) or 1
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                f = tf[term]
                s += self.idf.get(term, 0.0) * (f * 2.5) / (f + 1.5 * (1 - 0.75 + 0.75 * dl / self.avgdl))
            out.append(s)
        return out


class HybridRetriever:
    """Hybrid retriever over a VectorStore + an in-memory BM25 index.

    The retriever keeps its own copy of chunk texts for BM25. Call
    ``index(chunks)`` after ingestion (or after loading from the store).
    """

    def __init__(self, vector_store, embedding_service, k_retrieve: int = 15,
                 vector_weight: float = 0.7) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.k_retrieve = k_retrieve
        self.vector_weight = vector_weight
        self._texts: list[str] = []
        self._metadatas: list[dict] = []
        self._bm25: BM25 | None = None

    def index(self, texts: list[str], metadatas: list[dict]) -> None:
        self._texts = list(texts)
        self._metadatas = [dict(m) for m in metadatas]
        self._bm25 = BM25(self._texts) if self._texts else None

    def retrieve(self, query: str, filter_doc_ids: list[str] | None = None,
                 k: int | None = None) -> list[dict]:
        k = k or self.k_retrieve
        if not self._texts:
            return []
        query_emb = self.embedding_service.embed_query(query)
        vector_hits = self.vector_store.similarity_search(
            query_emb, k=len(self._texts), filter_doc_ids=filter_doc_ids
        )
        vec_scores = {h["metadata"].get("chunk_id"): h["score"] for h in vector_hits}
        bm25_scores = self._bm25.scores(query) if self._bm25 else [0.0] * len(self._texts)

        # Normalise each leg to [0, 1] before fusing.
        def _norm(values: list[float]) -> list[float]:
            lo, hi = min(values), max(values)
            if hi <= lo:
                return [0.0] * len(values)
            return [(v - lo) / (hi - lo) for v in values]

        vec_list = [vec_scores.get(m.get("chunk_id"), 0.0) for m in self._metadatas]
        vec_n, bm25_n = _norm(vec_list), _norm(bm25_scores)

        fused: list[dict] = []
        for i, (text, meta) in enumerate(zip(self._texts, self._metadatas)):
            if filter_doc_ids and meta.get("doc_id") not in filter_doc_ids:
                continue
            fused.append({
                "text": text,
                "metadata": meta,
                "score": self.vector_weight * vec_n[i] + (1 - self.vector_weight) * bm25_n[i],
                "vector_score": vec_n[i],
                "bm25_score": bm25_n[i],
            })
        fused.sort(key=lambda d: d["score"], reverse=True)
        return fused[:k]
