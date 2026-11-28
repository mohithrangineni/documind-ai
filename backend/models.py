"""Pydantic schemas for the DocuMind API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Source(BaseModel):
    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    score: float
    excerpt: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = None  # metadata filter; None = all docs


class ChatResponse(BaseModel):
    question: str
    rewritten_question: str
    answer: str
    sources: list[Source]
    citations: str
    latency_seconds: float


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int


class ChatMessage(BaseModel):
    question: str
    answer: str
    sources: list[Source] = []
