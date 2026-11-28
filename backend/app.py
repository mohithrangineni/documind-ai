"""FastAPI backend for DocuMind AI.

Endpoints:
    GET    /health
    POST   /documents/upload   (multipart PDF, one file per call; call repeatedly)
    GET    /documents
    DELETE /documents/{doc_id}
    POST   /chat
    GET    /chat/history

Run:  uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.models import ChatMessage, ChatRequest, ChatResponse, DocumentInfo
from backend.service import DocuMindService

app = FastAPI(title="DocuMind AI", version="0.1.0",
              description="RAG-based intelligent document assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_service: DocuMindService | None = None


def get_service() -> DocuMindService:
    global _service
    if _service is None:
        _service = DocuMindService(
            persist_directory=os.getenv("CHROMA_DIR", "./chroma_db"),
            data_dir=os.getenv("DATA_DIR", "./data"),
        )
    return _service


@app.get("/health")
def health():
    svc = get_service()
    return {
        "status": "ok",
        "documents": len(svc.documents),
        "chunks_indexed": svc.vector_store.count(),
        "embedding_model": svc.embedding_service.model_name,
        "using_fallback_embeddings": svc.embedding_service.using_fallback,
    }


@app.post("/documents/upload", response_model=DocumentInfo)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        return get_service().ingest_pdf(
            tmp_path, doc_id=uuid.uuid4().hex[:12], filename=file.filename
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return get_service().list_documents()


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not get_service().delete_document(doc_id):
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    return {"deleted": doc_id}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        result = get_service().ask(req.question, document_ids=req.document_ids)
    except Exception as exc:
        # LLMUnavailableError and friends surface as a clear 503, not a crash.
        from rag.rag_chain import LLMUnavailableError

        if isinstance(exc, LLMUnavailableError):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return result


@app.get("/chat/history", response_model=list[ChatMessage])
def chat_history():
    return get_service().chat_history
