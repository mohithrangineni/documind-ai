"""Embeddings: sentence-transformers/all-MiniLM-L6-v2 via LangChain.

The real model is loaded lazily (it downloads ~90 MB on first use and
needs torch). When it is unavailable -- offline dev, CI, tests -- the
service falls back to a deterministic hash embedding so the rest of the
pipeline (ingestion, retrieval, reranking, evaluation) still runs
end-to-end. The fallback is *not* a semantic embedding and is labelled
as such in logs and in evaluation output; never present fallback-based
numbers as model numbers.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DIMENSION = 384
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashEmbedding:
    """Deterministic, offline embedding: hashed bag-of-words, L2-normalised.

    Useful for tests / offline runs. Keyword overlap still ranks the
    right chunks first, which is exactly what the BM25 half of hybrid
    search exploits. Dimension matches MiniLM (384) so stores are
    interchangeable.
    """

    dimension = DEFAULT_DIMENSION

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for token in _TOKEN_RE.findall(text.lower()):
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class EmbeddingService:
    """Embedding service with a real-model path and an offline fallback."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        use_fallback: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self._embedder = None
        self._fallback = HashEmbedding()
        # Explicit opt-in for offline mode; otherwise try the real model
        # on first use and fall back with a warning if it cannot load.
        self._force_fallback = bool(use_fallback)
        self.using_fallback = bool(use_fallback)

    @property
    def dimension(self) -> int:
        return DEFAULT_DIMENSION

    def _load_real(self):
        if self._embedder is not None:
            return self._embedder
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._embedder = HuggingFaceEmbeddings(model_name=self.model_name)
            logger.info("Loaded embedding model %s", self.model_name)
        except Exception as exc:  # missing torch / no network / no model cache
            logger.warning(
                "Could not load %s (%s); using deterministic hash embeddings "
                "for offline use. Retrieval quality will be keyword-driven.",
                self.model_name,
                exc,
            )
            self.using_fallback = True
            self._embedder = None
        return self._embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._force_fallback:
            return self._fallback.embed_documents(texts)
        embedder = self._load_real()
        if embedder is None:
            return self._fallback.embed_documents(texts)
        return embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self._force_fallback:
            return self._fallback.embed_query(text)
        embedder = self._load_real()
        if embedder is None:
            return self._fallback.embed_query(text)
        return embedder.embed_query(text)
