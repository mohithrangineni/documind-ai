"""API tests use the real FastAPI app with an in-memory store.

Skipped gracefully if FastAPI/TestClient are not installed.
"""
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import backend.app as app_module
from backend.service import DocuMindService
from rag.rag_chain import ExtractiveLLM


@pytest.fixture()
def client(tmp_path):
    service = DocuMindService(
        persist_directory=str(tmp_path / "chroma"),
        data_dir=str(tmp_path / "data"),
        use_fallback_embeddings=True, use_fallback_reranker=True,
        llm=ExtractiveLLM(),
    )
    app_module._service = service
    return TestClient(app_module.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_history_empty_initially(client):
    assert client.get("/chat/history").json() == []


def test_upload_rejects_non_pdf(client):
    resp = client.post("/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert resp.status_code == 400
