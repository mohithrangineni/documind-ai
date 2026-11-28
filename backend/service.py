"""DocuMind service: ingestion pipeline + RAG wiring + chat history.

Single place that owns the EmbeddingService, VectorStore, HybridRetriever,
Reranker and RAGChain so the API, the evaluation script and tests share
exactly one pipeline.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path

from embeddings.embedding_service import EmbeddingService
from ingestion.chunker import chunk_text
from ingestion.pdf_loader import PDFLoader
from ingestion.text_cleaner import clean_text, remove_repeated_lines
from rag.rag_chain import ExtractiveLLM, RAGChain
from rag.reranker import CrossEncoderReranker
from rag.retriever import HybridRetriever
from vectorstore.vector_store import get_vector_store

logger = logging.getLogger(__name__)


class DocuMindService:
    def __init__(self, persist_directory: str = "./chroma_db",
                 data_dir: str = "./data", use_fallback_embeddings: bool | None = None,
                 llm=None, use_fallback_reranker: bool | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._history_file = self.data_dir / "chat_history.json"
        self.embedding_service = EmbeddingService(use_fallback=use_fallback_embeddings)
        self.vector_store = get_vector_store(persist_directory=persist_directory)
        self.retriever = HybridRetriever(self.vector_store, self.embedding_service)
        self.reranker = CrossEncoderReranker(use_fallback=use_fallback_reranker)
        self._llm = llm
        self._rag_chain: RAGChain | None = None
        self.documents: dict[str, dict] = {}  # doc_id -> info
        self._all_texts: list[str] = []
        self._all_metadatas: list[dict] = []
        self.chat_history: list[dict] = self._load_history()

    # -- pipeline ------------------------------------------------------
    def ingest_pdf(self, pdf_path: str | Path, doc_id: str | None = None,
                   filename: str | None = None) -> dict:
        """Full ingestion pipeline for one PDF. Returns document info."""
        pdf_path = Path(pdf_path)
        doc_id = doc_id or uuid.uuid4().hex[:12]
        loaded = PDFLoader().load(pdf_path, doc_id=doc_id)
        if filename:
            loaded.filename = filename
        cleaned_pages = remove_repeated_lines(
            [clean_text(p.text) for p in loaded.pages]
        )
        chunks, texts, metadatas = [], [], []
        for page, cleaned in zip(loaded.pages, cleaned_pages):
            for chunk in chunk_text(cleaned, doc_id, loaded.filename, page.page_number):
                chunks.append(chunk)
                texts.append(chunk.text)
                metadatas.append({
                    "doc_id": doc_id, "doc_name": loaded.filename,
                    "page_number": page.page_number, "chunk_id": chunk.chunk_id,
                })
        if not texts:
            raise ValueError(f"No extractable text found in {loaded.filename}")
        embeddings = self.embedding_service.embed_documents(texts)
        self.vector_store.add_documents(texts, embeddings, metadatas)
        self._all_texts.extend(texts)
        self._all_metadatas.extend(metadatas)
        self.retriever.index(self._all_texts, self._all_metadatas)
        info = {"doc_id": doc_id, "filename": loaded.filename,
                "num_pages": len(loaded.pages), "num_chunks": len(texts)}
        self.documents[doc_id] = info
        logger.info("Ingested %s: %d pages, %d chunks", loaded.filename, info["num_pages"], info["num_chunks"])
        return info

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        self.vector_store.delete_by_doc_id(doc_id)
        keep = [(t, m) for t, m in zip(self._all_texts, self._all_metadatas)
                if m.get("doc_id") != doc_id]
        self._all_texts = [t for t, _ in keep]
        self._all_metadatas = [m for _, m in keep]
        self.retriever.index(self._all_texts, self._all_metadatas)
        del self.documents[doc_id]
        return True

    def list_documents(self) -> list[dict]:
        return list(self.documents.values())

    # -- chat ----------------------------------------------------------
    @property
    def rag_chain(self) -> RAGChain:
        if self._rag_chain is None:
            llm = self._llm
            if llm is None and os.getenv("DOCUMIND_OFFLINE", "").lower() in ("1", "true"):
                llm = ExtractiveLLM()
            self._rag_chain = RAGChain(self.retriever, self.reranker, llm=llm)
        return self._rag_chain

    def ask(self, question: str, document_ids: list[str] | None = None) -> dict:
        result = self.rag_chain.ask(question, history=self.chat_history,
                                     filter_doc_ids=document_ids)
        entry = {"question": question, "answer": result["answer"], "sources": result["sources"]}
        self.chat_history.append(entry)
        self._save_history()
        return result

    # -- history persistence -------------------------------------------
    def _load_history(self) -> list[dict]:
        if self._history_file.exists():
            try:
                return json.loads(self._history_file.read_text())
            except Exception:
                return []
        return []

    def _save_history(self) -> None:
        try:
            self._history_file.write_text(json.dumps(self.chat_history, indent=2))
        except Exception as exc:
            logger.warning("Could not save chat history: %s", exc)
