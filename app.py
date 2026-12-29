"""DocWise AI – Streamlit single-page workspace (Night).

Run locally:   streamlit run app.py
Modes:
  * local-service (default): Streamlit calls the shared core in-process – works on Streamlit Community Cloud.
  * fastapi:     set DOCWISE_API_URL=http://localhost:8000 to call the FastAPI backend instead.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
try:  # Streamlit Cloud secrets -> environment (never printed)
    import os

    for k in ("GEMINI_API_KEY", "DOCWISE_LLM_MODEL", "DOCWISE_API_URL"):
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
except Exception:  # noqa: BLE001 - no secrets file
    pass

from docwise.ingestion.validator import PDFValidationError  # noqa: E402
from frontend.client import make_client  # noqa: E402
from frontend.components import evaluation  # noqa: E402
from frontend.components.answer import render_answer  # noqa: E402

st.set_page_config(page_title="DocWise AI", page_icon="📖", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT / 'frontend' / 'styles' / 'theme.css').read_text()}</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- session state
ss = st.session_state
if "session_id" not in ss:
    ss.session_id = uuid.uuid4().hex           # isolates this browser session's documents
    ss.conv_id = uuid.uuid4().hex[:12]
    ss.messages = []
    ss.selected = {}
    ss.pending = None
if "client" not in ss:
    ss.client = make_client(ss.session_id)
client = ss.client
from html import escape


def clear_chat():
    client.reset_conversation(ss.conv_id)
    ss.conv_id = uuid.uuid4().hex[:12]
    ss.messages = []
    ss.pending = None


def remove(doc_id):
    client.remove(doc_id)
    ss.selected.pop(doc_id, None)
    clear_chat()


with st.container(key="mast", horizontal=True, vertical_alignment="center"):
    st.markdown("""<div class="brand"><svg viewBox="0 0 48 42" fill="none" stroke="#ffc18f"
    stroke-width="3.2" stroke-linejoin="round"><path d="M24 38Q17 32 2 34V4Q17 2 24 9Q31 2 46 4V34Q31 32 24 38V9"/></svg>
    DocWise AI</div>""", unsafe_allow_html=True, width="stretch")
    st.button("Clear chat", key="clear", on_click=clear_chat)

st.markdown('<div class="section">Your documents</div>', unsafe_allow_html=True)
docs = client.documents()
with st.container(key="shelf"):
    for d in docs:
        did = d["doc_id"]
        ready = d["status"] == "indexed"
        with st.container(key="card_" + did, horizontal=True, vertical_alignment="center"):
            ss.selected[did] = st.checkbox(
                d["filename"] if ready else d["filename"] + " · " + d["status"],
                value=ready, disabled=not ready, key="sel_" + did, width="stretch")
            st.button("×", key="rm_" + did, help="Remove document", on_click=remove, args=(did,))
    uploads = st.file_uploader("Add PDF", type=["pdf"], accept_multiple_files=True,
                               label_visibility="collapsed", key=f"upload_{ss.get('batch', 0)}")

if uploads:
    errors = []
    for up in uploads:
        bar = st.progress(0.0, text="Processing " + up.name)
        try:
            rec = client.upload(up.getvalue(), up.name, progress=lambda stage, f: bar.progress(min(f, 1.0), text=stage))
            if rec.get("duplicate"):
                errors.append(f"{up.name} is already in your documents.")
        except PDFValidationError as exc:
            errors.append(str(exc))
        except Exception:
            errors.append(f"Could not index {up.name}. Check the PDF and model availability.")
        finally:
            bar.empty()
    ss.batch = ss.get("batch", 0) + 1
    ss.alerts = errors
    st.rerun()

for alert in ss.pop("alerts", []):
    st.warning(alert)
selected_ids = [d["doc_id"] for d in docs if d["status"] == "indexed" and ss.selected[d["doc_id"]]]
info = client.llm_info
modes = {
    "Ask": (None, ""),
    "Summarize": ("summarize", "Give me a short summary of the selected documents."),
    "Compare": ("compare", "Compare the selected documents: key topics, main figures and conclusions."),
    "Tables": ("tables", "Extract the main tables from the selected documents."),
}


def choose(label):
    ss.mode = label
    ss.pending = modes[label] if label != "Ask" else None


ss.setdefault("mode", "Ask")
with st.container(key="tabs", horizontal=True):
    for label in modes:
        st.button(label, key="act_" + label, type="primary" if ss.mode == label else "secondary",
                  on_click=choose, args=(label,))

if not docs:
    st.markdown("### Ask anything about your documents")
    st.write("Add a PDF to explore its text, tables and figures with page citations.")
    if info["live"]:
        st.caption("Document text and selected page images may be sent to the configured AI provider.")
elif not selected_ids:
    st.warning("Select a document by clicking its name.")
elif not ss.messages and not ss.pending:
    st.caption("Click a document to include or exclude it. Ask about text, figures or calculations.")

prompt = st.chat_input("Ask across your documents", disabled=not selected_ids)
action = None
if ss.pending:
    action, prompt = ss.pending
    ss.pending = None
if prompt and selected_ids:
    if action == "compare" and len(selected_ids) < 2:
        st.warning("Select at least two documents to compare.")
    else:
        with st.spinner("Checking the selected documents…"):
            try:
                data = client.chat(prompt, selected_ids, ss.conv_id, action)
            except Exception:
                data = {"answer": "Request failed. Please check your selection and try again.", "status": "error"}
        ss.messages.extend([{"role": "user", "content": prompt}, {"role": "assistant", "data": data}])


def turn(i):
    st.markdown(f'<div class="question">{escape(ss.messages[i]["content"])}</div>', unsafe_allow_html=True)
    render_answer(ss.messages[i+1]["data"], client, i, show_tech=ss.get("tech", False))


if ss.messages:
    turn(len(ss.messages)-2)
if len(ss.messages) > 2:
    with st.expander("Earlier questions"):
        for i in range(0, len(ss.messages)-2, 2):
            turn(i)

if not info["live"]:
    st.caption("Offline mode · Answers use document excerpts. Live chart reading is unavailable.")
with st.expander("About Project"):
    st.write("DocWise AI · Multimodal Document Analysis using RAG · Mamta Kumari and Umang Kumar")
    engine = getattr(getattr(client, "svc", None), "engine", None)
    st.caption(f"{info['provider']} · {info['model']} · {client.mode} · Grounding revision {getattr(engine, 'grounding_revision', 'unknown')}")
    st.caption("PyMuPDF → recursive chunks → FAISS + BM25 → rank fusion → reranking → verified answers")
    if os.getenv("DOCWISE_RETRIEVAL_MODE") == "bm25":
        st.caption("Keyword retrieval only")
    st.toggle("Show technical evidence view", key="tech")
with st.expander("Model Performance & Evaluation"):
    evaluation.compact(client.experiments())
    if st.toggle("Full evaluation"):
        evaluation.full(client.experiments())
