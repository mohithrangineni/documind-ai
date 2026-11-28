from embeddings.embedding_service import EmbeddingService
from rag.rag_chain import ExtractiveLLM, RAGChain
from rag.reranker import CrossEncoderReranker
from rag.retriever import HybridRetriever
from vectorstore.vector_store import InMemoryVectorStore


def _chain():
    svc = EmbeddingService(use_fallback=True)
    store = InMemoryVectorStore()
    texts = ["All production data must be encrypted with AES-256 encryption at rest and TLS 1.2 in transit.",
             "Total revenue for 2025 was 15.8 million dollars, an increase of 27 percent."]
    metas = [{"doc_id": "d1", "doc_name": "policy.pdf", "page_number": 1, "chunk_id": "c0"},
             {"doc_id": "d2", "doc_name": "fin2025.pdf", "page_number": 1, "chunk_id": "c1"}]
    store.add_documents(texts, svc.embed_documents(texts), metas)
    retriever = HybridRetriever(store, svc)
    retriever.index(texts, metas)
    return RAGChain(retriever, CrossEncoderReranker(use_fallback=True), llm=ExtractiveLLM())


def test_rag_chain_answers_with_citation():
    result = _chain().ask("What encryption is used for production data?")
    assert "AES-256" in result["answer"]
    assert result["sources"]
    assert result["sources"][0]["document_name"] == "policy.pdf"


def test_rag_chain_hallucination_control_for_missing_evidence():
    result = _chain().ask("What is the CEO's favourite colour?")
    assert "could not find" in result["answer"].lower()
    assert result["sources"] == []


def test_query_rewriter_expands_vague_question():
    from rag.query_rewriter import QueryRewriter
    rewritten = QueryRewriter().rewrite("Summarize this document")
    assert "summary" in rewritten.lower()


def test_query_rewriter_does_not_inherit_unrelated_history():
    from rag.query_rewriter import QueryRewriter
    history = [{"question": "What is the CEO's favourite colour?"}]
    rewritten = QueryRewriter().rewrite("What was total revenue in 2025?", history=history)
    assert "favourite colour" not in rewritten


def test_query_rewriter_resolves_fragment_follow_up():
    from rag.query_rewriter import QueryRewriter
    history = [{"question": "What was total revenue in 2024?"}]
    rewritten = QueryRewriter().rewrite("And in 2025?", history=history)
    assert "total revenue in 2024" in rewritten
