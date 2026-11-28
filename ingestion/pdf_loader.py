"""PDF text extraction with PyMuPDF.

Each page is returned separately so citations can point at the exact
page an answer came from.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class LoadedPage:
    page_number: int  # 1-based, matches the PDF reader
    text: str


@dataclass
class LoadedDocument:
    doc_id: str
    filename: str
    pages: list[LoadedPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class PDFLoader:
    """Extract text from a PDF file, page by page."""

    def load(self, path: str | Path, doc_id: str | None = None) -> LoadedDocument:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF files are supported, got: {path.name}")
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:  # pragma: no cover - exercised in CI with PyMuPDF
            raise ImportError(
                "PyMuPDF is required for PDF extraction. Install it with: "
                "pip install PyMuPDF"
            ) from exc

        doc_id = doc_id or path.stem
        pages: list[LoadedPage] = []
        with fitz.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                pages.append(LoadedPage(page_number=i, text=page.get_text() or ""))
        if not pages:
            raise ValueError(f"No pages found in PDF: {path.name}")
        return LoadedDocument(doc_id=doc_id, filename=path.name, pages=pages)
