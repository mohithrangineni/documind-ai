"""RAG chain: rewrite -> hybrid retrieve (top 15) -> rerank (top 5)
-> grounded LLM generation -> citations, with hallucination control.

LLM providers (pluggable, chosen by ``get_llm``):
- OpenAI ``gpt-4o-mini`` when ``OPENAI_API_KEY`` is set.
- Ollama ``llama3.1`` (http://localhost:11434) when reachable.
- Otherwise ``LLMUnavailableError`` -- never a silent hallucination.
For offline tests / evaluation, pass ``llm=ExtractiveLLM()`` explicitly:
it answers by quoting the most relevant retrieved sentences, which is
grounded by construction and lets the pipeline run with no API key.
"""
from __future__ import annotations

import logging
import os
import re
import time

from .citation_handler import build_sources, format_citations
from .query_rewriter import QueryRewriter
from .reranker import CrossEncoderReranker
from .retriever import HybridRetriever

logger = logging.getLogger(__name__)

NOT_FOUND = (
    "I could not find the answer in the documents you uploaded. "
    "Try rephrasing your question or uploading the document that contains it."
)

SYSTEM_PROMPT = """You are DocuMind, a document assistant. Answer the question using
ONLY the context below, which comes from the user's uploaded documents.
- If the context does not contain the answer, say exactly: "I could not find the answer in the documents."
- Quote or closely paraphrase the context; do not add facts from outside it.
- Be concise. When a number, date, or name matters, copy it exactly."""

# Generic words that carry no evidence on their own (a "summarize this
# document" question has no specific keywords, so it must not be gated).
# Includes ordinary stopwords: without them, a word like "the" matches
# every chunk and the hallucination gate never fires.
_GENERIC = {"summarize", "summarise", "summary", "main", "findings", "overview",
            "compare", "comparison", "differences", "difference", "document",
            "documents", "this", "that", "these", "those", "what", "which",
            "about", "tell", "give", "list", "find", "show", "explain",
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "and", "or", "of", "to", "in", "on", "at", "for", "with", "by",
            "from", "as", "it", "its", "he", "she", "they", "we", "you", "have",
            "has", "had", "can", "could", "would", "should", "do", "does", "did",
            "there", "here", "when", "where", "who", "whom", "whose", "how", "why",
            "not", "no", "yes", "per", "than", "then", "into", "over", "under"}
_WORD_RE = re.compile(r"[a-z0-9]+")


def _evidence_score(question: str, chunks: list[dict]) -> float:
    """Max share of the question's specific content words found in a chunk.

    Retrieval scores are min-max normalised, so they are ~1.0 even for an
    irrelevant question when only a few chunks exist. This lexical check
    is the actual hallucination gate: no shared content word = no evidence.
    Returns 1.0 for purely vague questions (no specific words to check).
    """
    words = {_w for _w in _WORD_RE.findall(question.lower()) if _w not in _GENERIC and len(_w) > 2}
    if not words:
        return 1.0
    best = 0.0
    for chunk in chunks:
        hay = set(_WORD_RE.findall(chunk.get("text", "").lower()))
        best = max(best, len(words & hay) / len(words))
    return best


class LLMUnavailableError(RuntimeError):
    """No LLM provider is configured or reachable."""


# ---------------------------------------------------------------- LLM clients
class OpenAILLM:
    """gpt-4o-mini via the OpenAI API (key from env, never hardcoded)."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise LLMUnavailableError("OPENAI_API_KEY is not set.")
        self._client = None

    def __call__(self, prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMUnavailableError("openai package not installed: pip install openai") from exc
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip()


class OllamaLLM:
    """Local llama3.1 via Ollama (default http://localhost:11434)."""

    def __init__(self, model: str = "llama3.1", base_url: str | None = None) -> None:
        self.model = model
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

    def is_available(self) -> bool:
        try:
            import httpx

            return httpx.get(f"{self.base_url}/api/tags", timeout=3).status_code == 200
        except Exception:
            return False

    def __call__(self, prompt: str) -> str:
        try:
            import httpx
        except ImportError as exc:
            raise LLMUnavailableError("httpx not installed: pip install httpx") from exc
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "stream": False,
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": prompt}]},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


class ExtractiveLLM:
    """Offline grounded fallback: answer with the best retrieved sentences.

    Explicitly opt-in (tests / evaluation). It cannot hallucinate beyond
    the retrieved context because it only quotes it. Sentences are scored
    by overlap with the question's content words (not just taken in
    order), and the "[Source: ...]" tags the chain adds to the context
    are stripped so they never leak into the answer.
    """

    def __call__(self, prompt: str) -> str:
        context = prompt.split("Context:\n", 1)[-1].rsplit("\n\nQuestion:", 1)[0]
        question = prompt.rsplit("Question:", 1)[-1].rsplit("Answer:", 1)[0]
        context = re.sub(r"\[Source:[^\]]+\]\s*", "", context)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
        if not sentences:
            return "I could not find the answer in the documents."
        q_words = {w for w in _WORD_RE.findall(question.lower())
                   if w not in _GENERIC and len(w) > 2}
        if not q_words:
            return " ".join(sentences[:4])
        scored = []
        for i, sent in enumerate(sentences):
            hay = set(_WORD_RE.findall(sent.lower()))
            scored.append((len(q_words & hay), i, sent))
        # Top sentences by question overlap, returned in document order.
        best = sorted(sorted(scored, key=lambda t: (-t[0], t[1]))[:4], key=lambda t: t[1])
        if best[0][0] == 0:
            return " ".join(sentences[:2])
        return " ".join(s for _, _, s in best)


def get_llm():
    """Pick the configured provider: OpenAI -> Ollama -> error."""
    if os.getenv("OPENAI_API_KEY"):
        return OpenAILLM()
    ollama = OllamaLLM()
    if ollama.is_available():
        logger.info("Using Ollama (%s)", ollama.model)
        return ollama
    raise LLMUnavailableError(
        "No LLM available. Set OPENAI_API_KEY for OpenAI gpt-4o-mini, "
        "or run Ollama locally (ollama pull llama3.1 && ollama serve)."
    )


# ---------------------------------------------------------------- RAG chain
class RAGChain:
    def __init__(self, retriever: HybridRetriever, reranker: CrossEncoderReranker,
                 llm=None, min_score: float = 0.05) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm  # lazy: resolved by get_llm() on first ask if None
        self.rewriter = QueryRewriter()
        self.min_score = min_score

    def _llm(self):
        if self.llm is None:
            self.llm = get_llm()
        return self.llm

    def ask(self, question: str, history: list[dict] | None = None,
            filter_doc_ids: list[str] | None = None) -> dict:
        started = time.time()
        history = history or []
        rewritten = self.rewriter.rewrite(question, history=history)
        candidates = self.retriever.retrieve(rewritten, filter_doc_ids=filter_doc_ids, k=15)
        if not candidates or max(c.get("score", 0.0) for c in candidates) < self.min_score:
            return self._result(question, rewritten, NOT_FOUND, [], time.time() - started, retrieved=0)

        top = self.reranker.rerank(rewritten, candidates, top_k=5)
        if _evidence_score(rewritten, top) == 0.0:
            return self._result(question, rewritten, NOT_FOUND, [], time.time() - started, retrieved=len(candidates))
        context = "\n\n".join(
            f"[Source: {c['metadata'].get('doc_name')} p.{c['metadata'].get('page_number')}] {c['text']}"
            for c in top
        )
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        try:
            answer = self._llm()(prompt)
        except LLMUnavailableError:
            raise
        except Exception as exc:
            logger.exception("LLM call failed")
            answer = f"LLM error: {exc}"
        if not answer or "could not find" in answer.lower():
            answer = NOT_FOUND
        return self._result(question, rewritten, answer, top, time.time() - started,
                            retrieved=len(candidates))

    def _result(self, question, rewritten, answer, top, latency, retrieved=0):
        sources = build_sources(top)
        return {
            "question": question,
            "rewritten_question": rewritten,
            "answer": answer,
            "sources": sources,
            "citations": format_citations(sources),
            "latency_seconds": round(latency, 3),
            "num_retrieved": retrieved,
            "num_used": len(top),
        }
