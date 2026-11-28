"""Query rewriting: turn vague / follow-up questions into good searches.

- Vague questions ("summarize this", "what are the main findings?")
  are expanded with the document context so retrieval has keywords.
- Follow-ups ("what about security?", "and in 2025?") inherit the
  previous question / document from chat history.
- With an LLM available, rewriting is LLM-based; otherwise a
  deterministic heuristic runs (used in tests / offline mode).
"""
from __future__ import annotations

_VAGUE = {
    "summarize": "summary overview main points key findings",
    "summarise": "summary overview main points key findings",
    "main findings": "findings results conclusions key points",
    "main points": "overview key points summary",
    "overview": "overview summary introduction",
    "compare": "comparison differences 2024 2025",
}


class QueryRewriter:
    def __init__(self, llm=None) -> None:
        self.llm = llm  # optional callable(text) -> str

    def rewrite(self, question: str, history: list[dict] | None = None,
                doc_names: list[str] | None = None) -> str:
        question = (question or "").strip()
        if not question:
            return question
        history = history or []

        # Follow-up resolution: only for genuinely fragmentary questions
        # ("and in 2025?", "what about security?") -- a complete standalone
        # question ("What was total revenue in 2025?") must NOT inherit the
        # previous, possibly unrelated, question.
        lowered_q = question.lower()
        is_fragment = (
            len(question.split()) <= 4
            or lowered_q.startswith(("and ", "also ", "what about", "how about", "and in ", "and for "))
            or any(p in lowered_q.split() for p in ("it", "that", "those", "them", "this"))
        )
        if history and is_fragment:
            last_q = history[-1].get("question", "") if isinstance(history[-1], dict) else ""
            if last_q and not any(w in lowered_q for w in ("summar", "compare")):
                question = f"{question} (in the context of: {last_q})"

        if self.llm is not None:
            try:
                rewritten = self.llm(
                    "Rewrite this question for document search, keeping its meaning "
                    f"and adding likely keywords. Question: {question}"
                )
                if rewritten and rewritten.strip():
                    return rewritten.strip()
            except Exception:
                pass  # fall through to heuristic

        lowered = question.lower()
        expansions = [exp for key, exp in _VAGUE.items() if key in lowered]
        if expansions:
            return f"{question} {' '.join(expansions)}"
        return question
