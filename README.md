# DocuMind AI — Intelligent Document Assistant

An end-to-end Retrieval-Augmented Generation (RAG) application: upload one or
more PDFs, ask questions in natural language, and get answers grounded in the
documents — with source citations (document name + page number).

> **Status:** Level 1 MVP + Level 2 Advanced RAG implemented and verified
> end-to-end (see [Evaluation](#evaluation)). Level 3 production features are
> listed under [Roadmap](#roadmap).

## Problem

A company with hundreds of documents — technical docs, policies, financial
reports, manuals — forces employees to read pages to find one answer. DocuMind
lets them ask instead:

- "Summarize this document."
- "What are the main findings?"
- "What does the document say about cloud infrastructure?"
- "Compare the 2024 and 2025 financial reports."
- "Find the section discussing data security."
- "What are the differences between these two documents?"

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF upload] --> B[PyMuPDF extraction]
        B --> C[Clean: headers/footers,\nwhitespace]
        C --> D[Chunk: 1000 chars,\n200 overlap]
        D --> E[Embeddings:\nall-MiniLM-L6-v2]
        E --> F[(Chroma vector store)]
    end
    subgraph QA
        G[Question] --> H[Query rewriting\n+ conversational memory]
        H --> I[Hybrid retrieval:\nvector + BM25, top 15]
        I --> J[Cross-encoder\nreranking, top 5]
        J --> K[LLM generation\nOpenAI / Ollama]
        K --> L[Answer + citations\n(doc, page, chunk)]
    end
    F --> I
```

**Two pipelines:**

- **Ingestion:** PDF upload → text extraction (PyMuPDF) → cleaning →
  semantic chunking → embeddings → vector store (+ metadata: document name,
  page number, chunk ID).
- **Question answering:** question → query rewriting → hybrid retrieval
  (top 15) → cross-encoder reranking (top 5) → context building → LLM
  generation → citations. If no evidence is found, the answer is
  *"I could not find the answer in the documents"* — never a hallucinated
  answer.

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.12 |
| Backend | FastAPI |
| RAG orchestration | LangChain |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (via LangChain) |
| Reranker | cross-encoder `ms-marco-MiniLM-L-6-v2` |
| Vector store | Chroma (local `./chroma_db`) — pgvector swap documented below |
| LLM | OpenAI `gpt-4o-mini` (if `OPENAI_API_KEY` set), else Ollama `llama3.1` |
| Frontend | Streamlit |
| Container / CI | Docker, docker-compose, GitHub Actions |

## Project structure

```
documind-ai/
├── backend/        FastAPI app (app.py), service wiring (service.py), schemas (models.py)
├── frontend/       Streamlit UI (app.py)
├── ingestion/      pdf_loader.py, text_cleaner.py, chunker.py
├── rag/            retriever.py (hybrid), reranker.py, query_rewriter.py,
│                   rag_chain.py (LLM providers + hallucination control),
│                   citation_handler.py
├── embeddings/     embedding_service.py (MiniLM, offline hash fallback)
├── vectorstore/    vector_store.py (Chroma default, in-memory fallback,
│                   pgvector swap point — see below)
├── evaluation/     evaluation.py, qa_dataset.json (21 Q/A), results.json
├── tests/          pytest suite (21 tests)
├── data/           sample PDFs + generate_sample_pdfs.py
├── main.py         uvicorn entry point
├── requirements.txt  Dockerfile  docker-compose.yml  .env.example
└── .github/workflows/ci.yml
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY, or run Ollama locally

# Sample data (3 PDFs, 2 pages each: a cloud policy + 2024/2025 financials)
python data/generate_sample_pdfs.py

# Backend
uvicorn main:app --reload --port 8000

# Frontend (second terminal)
streamlit run frontend/app.py
# Backend: http://localhost:8000  ·  Frontend: http://localhost:8501
```

**No API key?** The app still runs offline for development and tests:
`DOCUMIND_OFFLINE=1` uses deterministic hash embeddings + an extractive LLM
that quotes retrieved sentences. Retrieval quality in that mode is
keyword-driven — it is a dev/test fallback, not the production path.

```bash
DOCUMIND_OFFLINE=1 uvicorn main:app --port 8000
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Status, document/chunk counts, embedding mode |
| POST | `/documents/upload` | Upload one PDF (multipart `file`) |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{id}` | Delete document + its vectors |
| POST | `/chat` | Ask a question (`{"question": "...", "document_ids": [...]}`) |
| GET | `/chat/history` | Conversation history |

Example:

```bash
curl -F "file=@data/financial-summary-2025.pdf" http://localhost:8000/documents/upload
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"question": "What was total revenue in 2025?"}'
```

Response includes `answer`, `sources` (document name, page, chunk ID, score)
and a human-readable `citations` block.

## Sample Q&A (verified against the sample PDFs)

| Question | Answer (abridged) | Source |
|---|---|---|
| What was total revenue in 2025? | 15.8 million dollars, up 27% vs 2024 | financial-summary-2025.pdf, p.1 |
| What encryption is used for production data? | AES-256 at rest, TLS 1.2+ in transit | cloud-infrastructure-policy.pdf, p.1 |
| How quickly must a security incident be reported? | Within 1 hour of discovery | cloud-infrastructure-policy.pdf, p.2 |
| Compare total revenue in 2024 and 2025. | $12.4M → $15.8M (18% → 27% growth) | both financial summaries, p.1 |
| What is the CEO's favourite colour? | *I could not find the answer in the documents…* | — (hallucination control) |

## Evaluation

Run: `python -m evaluation.evaluation` — no API key needed. It ingests the
3 sample PDFs and scores 21 questions from `evaluation/qa_dataset.json`
against two modes: **baseline** (vector-only, no reranking) and **advanced**
(hybrid search + cross-encoder reranking). Metrics are computed locally
(token-overlap faithfulness/relevancy, keyword-based context precision/recall,
Recall@5, latency, estimated OpenAI cost). RAGAS is the optional LLM-judge
upgrade — see `evaluation/evaluation.py`.

**Measured results (2026-11-28, offline mode: hash embeddings + extractive
LLM, 3 docs / 10 chunks):**

| Metric | Baseline (vector-only) | Advanced (hybrid + rerank) |
|---|---|---|
| Faithfulness | 1.000 | 1.000 |
| Answer relevancy | 0.402 | 0.399 |
| Context precision | 0.543 | 0.543 |
| Context recall | 1.000 | 1.000 |
| Recall@5 | 1.000 | 1.000 |
| Latency (s/question) | 0.001 | 0.002 |
| Est. cost / query (OpenAI gpt-4o-mini) | $0.0002 | $0.0002 |

**Read these numbers honestly:** with only 10 chunks in the corpus, top-5
retrieval covers half the corpus, so Recall@5 and context recall saturate at
1.0 and the two modes are effectively tied (relevancy differs by 0.003).
Faithfulness is 1.0 by construction for the extractive offline LLM (it only
quotes retrieved text). The point of this table is that the harness works and
is reproducible — rerun it on a larger, real corpus with the MiniLM +
cross-encoder models loaded to see hybrid + reranking differentiate. Full
per-question results: `evaluation/results.json` (regenerated on each run).

## Tests

```bash
python -m pytest tests/ -q   # 21 tests, all passing (2026-11-28)
python -m ruff check .        # lint clean
```

Tests cover the chunker, cleaner (including header/footer removal on 2-page
docs), hybrid retriever, reranker, citation handler, RAG chain
(hallucination control + follow-up rewriting), and the FastAPI endpoints.
LLM/embeddings are mocked or use the offline fallback, so tests run with no
network and no model downloads.

## Deployment

- **Frontend:** Streamlit Community Cloud (`frontend/app.py`, set `API_URL`).
- **Backend:** Render / AWS (`uvicorn main:app`, see `Dockerfile`).
- **Vector DB:** Chroma locally; for production, Supabase PostgreSQL +
  pgvector.
- **CI:** GitHub Actions runs lint + pytest + offline evaluation on every push.

### Swapping Chroma for PostgreSQL + pgvector

`vectorstore/vector_store.py` is the only module that talks to a vector
store. Implement the same `VectorStore` interface (`add_documents`,
`similarity_search`, `delete_by_doc_id`, `count`) against
`langchain_postgres.PGVector`, then set `VECTOR_STORE=pgvector` (and
`DATABASE_URL`) — `rag/` and `backend/` need no changes. A commented
`pgvector` service is already in `docker-compose.yml`.

### Docker

```bash
docker compose up --build
# backend on :8000, frontend on :8501
```

## Roadmap (Level 3)

- Auth + per-user document collections
- Background ingestion jobs, Redis caching, rate limiting
- Token usage / cost tracking, evaluation dashboard, thumbs up/down feedback
- Prompt-injection guardrails for uploaded documents
- pgvector deployment + RAGAS evaluation with an LLM judge

## Resume description (use after testing with a real LLM)

> **DocuMind AI — Enterprise RAG-Based Document Intelligence Platform.**
> Built an end-to-end RAG application with Python, LangChain, FastAPI and
> Chroma (pgvector-ready) for question answering over PDFs. Implemented PDF
> ingestion, semantic chunking, hybrid vector + BM25 retrieval, cross-encoder
> reranking and LLM generation with page-level citations. Added query
> rewriting, conversational memory, metadata filtering and hallucination
> control, plus a no-key evaluation harness (faithfulness, context
> precision/recall, Recall@5) and Docker + GitHub Actions CI.
