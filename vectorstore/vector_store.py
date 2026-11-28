"""Vector-store abstraction.

Default: Chroma (local, persisted to ``./chroma_db``) -- no Postgres
needed to run the MVP.

Swap-in point for PostgreSQL + pgvector: implement the same
``VectorStore`` interface against pgvector (e.g. LangChain's
``PGVector`` store, same ``add_documents / similarity_search_with_score /
delete`` methods) and change ``get_vector_store`` / the
``VECTOR_STORE`` env var. Nothing in ``rag/`` or ``backend/`` talks to
Chroma directly, so the swap is confined to this module.
Set ``VECTOR_STORE=pgvector`` (once implemented) or ``VECTOR_STORE=chromadb``.
"""
from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class VectorStore(ABC):
    @abstractmethod
    def add_documents(self, texts: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> list[str]:
        """Store texts+embeddings. Returns chunk ids (from metadatas)."""

    @abstractmethod
    def similarity_search(self, query_embedding: list[float], k: int = 5, filter_doc_ids: list[str] | None = None) -> list[dict]:
        """Return [{'text', 'metadata', 'score'}] sorted by score desc."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks for a document. Returns number deleted."""

    @abstractmethod
    def count(self) -> int:
        ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryVectorStore(VectorStore):
    """Cosine-similarity store kept in memory. Offline fallback / tests."""

    def __init__(self) -> None:
        self._items: list[dict] = []

    def add_documents(self, texts, embeddings, metadatas):
        for text, emb, meta in zip(texts, embeddings, metadatas):
            self._items.append({"text": text, "embedding": list(emb), "metadata": dict(meta)})
        return [m.get("chunk_id", "") for m in metadatas]

    def similarity_search(self, query_embedding, k=5, filter_doc_ids=None):
        scored = []
        for item in self._items:
            if filter_doc_ids and item["metadata"].get("doc_id") not in filter_doc_ids:
                continue
            scored.append(
                {"text": item["text"], "metadata": item["metadata"],
                 "score": _cosine(query_embedding, item["embedding"])}
            )
        scored.sort(key=lambda d: d["score"], reverse=True)
        return scored[:k]

    def delete_by_doc_id(self, doc_id):
        before = len(self._items)
        self._items = [i for i in self._items if i["metadata"].get("doc_id") != doc_id]
        return before - len(self._items)

    def count(self) -> int:
        return len(self._items)


class ChromaVectorStore(VectorStore):
    """Chroma persistent store (``langchain-chroma`` + ``chromadb``)."""

    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "documind") -> None:
        try:
            from langchain_chroma import Chroma
            from langchain_core.documents import Document
            from langchain_core.embeddings import Embeddings
        except ImportError as exc:
            raise ImportError(
                "Chroma dependencies missing. Install with: "
                "pip install chromadb langchain-chroma langchain-core"
            ) from exc
        self._Chroma, self._Document, self._Embeddings = Chroma, Document, Embeddings
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._store = None
        self._embedding_fn = None

    def _get_store(self, embedding_fn=None):
        if self._store is None:
            # A no-op embeddings object: we pass pre-computed embeddings
            # via add_documents, so Chroma must not re-embed on query.
            # langchain-chroma still requires an embedding function object;
            # we supply one that returns the stored vectors unchanged is
            # not possible, so instead this store is used through
            # add_texts / similarity_search_by_vector below with a
            # passthrough embedding function.
            self._embedding_fn = embedding_fn or _PassthroughEmbeddings()
            self._store = self._Chroma(
                persist_directory=self.persist_directory,
                collection_name=self.collection_name,
                embedding_function=self._embedding_fn,
            )
        return self._store

    def add_documents(self, texts, embeddings, metadatas):
        store = self._get_store()
        ids = [m.get("chunk_id", f"chunk-{i}") for i, m in enumerate(metadatas)]
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids, embeddings=embeddings)
        return ids

    def similarity_search(self, query_embedding, k=5, filter_doc_ids=None):
        store = self._get_store()
        where = {"doc_id": {"$in": filter_doc_ids}} if filter_doc_ids else None
        # similarity_search_by_vector returns (Document, score) with
        # distance (lower = closer) for Chroma; convert to similarity.
        results = store.similarity_search_by_vector(
            embedding=query_embedding, k=k, filter=where
        )
        out = []
        for doc, distance in results:
            out.append({
                "text": doc.page_content,
                "metadata": dict(doc.metadata),
                "score": 1.0 / (1.0 + float(distance)),
            })
        out.sort(key=lambda d: d["score"], reverse=True)
        return out

    def delete_by_doc_id(self, doc_id):
        store = self._get_store()
        # Chroma delete by where-clause on metadata.
        existing = store.get(where={"doc_id": doc_id})
        ids = existing.get("ids", []) if isinstance(existing, dict) else []
        if ids:
            store.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        store = self._get_store()
        return store._collection.count()


class _PassthroughEmbeddings:
    """Embeddings stub for Chroma when vectors are pre-computed."""

    def embed_documents(self, texts):
        raise RuntimeError("ChromaVectorStore expects pre-computed embeddings; use add_documents().")

    def embed_query(self, text):
        raise RuntimeError("Use similarity_search() with a pre-computed query embedding.")


def get_vector_store(persist_directory: str = "./chroma_db", backend: str | None = None) -> VectorStore:
    """Factory. ``backend``: 'chromadb' (default), 'memory', or 'pgvector'.

    pgvector is documented, not yet implemented -- see module docstring.
    Chroma falls back to in-memory with a warning when chromadb is absent.
    """
    import os

    backend = (backend or os.getenv("VECTOR_STORE", "chromadb")).lower()
    if backend == "memory":
        return InMemoryVectorStore()
    if backend == "pgvector":
        raise NotImplementedError(
            "pgvector store is not implemented yet. Implement VectorStore "
            "against langchain_postgres.PGVector in vectorstore/vector_store.py "
            "and set VECTOR_STORE=pgvector. Chroma remains the default."
        )
    try:
        store = ChromaVectorStore(persist_directory=persist_directory)
        store._get_store()  # fail fast if chromadb is broken
        return store
    except Exception as exc:
        logger.warning("Chroma unavailable (%s); using in-memory vector store.", exc)
        return InMemoryVectorStore()
