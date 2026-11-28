from embeddings.embedding_service import EmbeddingService
from rag.reranker import CrossEncoderReranker
from rag.retriever import HybridRetriever
from vectorstore.vector_store import InMemoryVectorStore


def _make_retriever():
    svc = EmbeddingService(use_fallback=True)
    store = InMemoryVectorStore()
    texts = [
        "All production data must be encrypted with AES-256 encryption at rest.",
        "Total revenue for 2025 was 15.8 million dollars, up 27 percent.",
        "Headcount at the end of 2025 was 102 employees.",
    ]
    metas = [{"doc_id": "d1", "doc_name": "policy.pdf", "page_number": 1, "chunk_id": f"c{i}"}
             for i in range(3)]
    store.add_documents(texts, svc.embed_documents(texts), metas)
    retriever = HybridRetriever(store, svc)
    retriever.index(texts, metas)
    return retriever, texts


def test_hybrid_retriever_finds_encryption_chunk():
    retriever, _ = _make_retriever()
    hits = retriever.retrieve("What encryption is used for production data?")
    assert hits[0]["metadata"]["chunk_id"] == "c0"


def test_hybrid_retriever_metadata_filter():
    retriever, _ = _make_retriever()
    hits = retriever.retrieve("revenue 2025", filter_doc_ids=["nope"])
    assert hits == []


def test_reranker_returns_top_k_and_keeps_best_first():
    reranker = CrossEncoderReranker(use_fallback=True)
    candidates = [
        {"text": "Revenue was 15.8 million dollars in 2025.", "metadata": {}, "score": 0.1},
        {"text": "The office has blue chairs and a kitchen.", "metadata": {}, "score": 0.9},
    ]
    top = reranker.rerank("What was revenue in 2025?", candidates, top_k=1)
    assert len(top) == 1
    assert "15.8" in top[0]["text"]
