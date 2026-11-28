"""Text cleaning: whitespace, headers/footers, page numbers, noise."""
from __future__ import annotations

import re
from collections import Counter


def remove_repeated_lines(pages_text: list[str], min_occurrences: int = 2) -> list[str]:
    """Drop lines that repeat on many pages (headers / footers).

    A line is treated as a header/footer when the identical stripped line
    appears on at least ``min_occurrences`` pages and on more than half
    of all pages. Short repeated lines only.
    """
    if len(pages_text) < 2:
        return pages_text
    counts: Counter[str] = Counter()
    for text in pages_text:
        for line in {ln.strip() for ln in text.splitlines() if ln.strip()}:
            counts[line] += 1
    n = len(pages_text)
    boilerplate = {
        line
        for line, c in counts.items()
        if c >= min_occurrences and c > n / 2 and len(line) < 120
    }
    if not boilerplate:
        return pages_text
    return [
        "\n".join(ln for ln in text.splitlines() if ln.strip() not in boilerplate)
        for text in pages_text
    ]


_PAGE_NUMBER_RE = re.compile(r"^\s*(page\s+)?\d+\s*(/\s*\d+)?\s*$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalise one page of extracted PDF text."""
    if not text:
        return ""
    # De-hyphenate words split across line breaks: "infra-\nstructure" -> "infrastructure"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _PAGE_NUMBER_RE.match(line):
            continue
        # Collapse internal whitespace, drop control characters.
        line = re.sub(r"\s+", " ", line)
        line = "".join(ch for ch in line if ch.isprintable() or ch in "\t")
        if line:
            lines.append(line)
    # Join, then collapse 3+ newlines / repeated spaces left by extraction.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
