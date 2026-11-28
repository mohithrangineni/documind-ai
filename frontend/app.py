"""Streamlit frontend for DocuMind AI.

Run:  streamlit run frontend/app.py
Backend must be running at API_URL (default http://localhost:8000).
"""
from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")
st.title("📄 DocuMind AI — Intelligent Document Assistant")
st.caption("Upload PDFs, ask questions in plain English, get answers with page citations.")

# -- health ------------------------------------------------------------
try:
    health = httpx.get(f"{API_URL}/health", timeout=5).json()
    st.success(f"Backend OK — {health['documents']} document(s), "
               f"{health['chunks_indexed']} chunks indexed")
    if health.get("using_fallback_embeddings"):
        st.warning("Running with offline fallback embeddings (no sentence-transformers model loaded).")
except Exception:
    st.error(f"Backend not reachable at {API_URL}. Start it with: uvicorn main:app --port 8000")
    st.stop()

# -- sidebar: upload + document list -----------------------------------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            with st.spinner(f"Ingesting {f.name} …"):
                resp = httpx.post(f"{API_URL}/documents/upload",
                                  files={"file": (f.name, f.getvalue(), "application/pdf")},
                                  timeout=300)
            if resp.status_code == 200:
                st.success(f"Indexed {f.name}")
            else:
                st.error(f"{f.name}: {resp.text}")
        st.rerun()

    docs = httpx.get(f"{API_URL}/documents", timeout=10).json()
    if not docs:
        st.info("No documents yet — upload a PDF to start.")
    for doc in docs:
        col1, col2 = st.columns([4, 1])
        col1.write(f"📄 {doc['filename']} ({doc['num_pages']} pages, {doc['num_chunks']} chunks)")
        if col2.button("🗑️", key=f"del-{doc['doc_id']}"):
            httpx.delete(f"{API_URL}/documents/{doc['doc_id']}", timeout=10)
            st.rerun()

# -- chat ---------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for src in msg.get("sources", []):
            st.caption(f"📎 {src['document_name']}, p.{src['page_number']} — {src['excerpt'][:200]}")

question = st.chat_input("Ask about your documents…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            resp = httpx.post(f"{API_URL}/chat", json={"question": question}, timeout=300)
        if resp.status_code == 503:
            st.error(f"LLM not configured: {resp.json().get('detail')}")
            st.stop()
        if resp.status_code != 200:
            st.error(f"Error: {resp.text}")
            st.stop()
        result = resp.json()
        st.markdown(result["answer"])
        st.caption(f"⏱ {result['latency_seconds']}s · Sources:")
        for src in result["sources"]:
            st.caption(f"📎 {src['document_name']}, p.{src['page_number']} (score {src['score']})")
        st.session_state.messages.append(
            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        )
