"""DocWise AI – Streamlit single-page workspace (Reader).

Run locally:   streamlit run app.py
Modes:
  * local-service (default): Streamlit calls the shared core in-process – works on Streamlit Community Cloud.
  * fastapi:     set DOCWISE_API_URL=http://localhost:8000 to call the FastAPI backend instead.
"""
from __future__ import annotations

import subprocess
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
    ss.focus = None


def remove(doc_id):
    client.remove(doc_id)
    ss.selected.pop(doc_id, None)
    ss.pop("picture", None)
    ss.pop("last_page", None)
    clear_chat()


from frontend.reader import target

docs = client.documents()
with st.container(key="mast", horizontal=True, vertical_alignment="center"):
    st.markdown("""<div class="brand"><svg viewBox="0 0 48 42" fill="none" stroke="#1238be"
    stroke-width="3.2" stroke-linejoin="round"><path d="M24 38Q17 32 2 34V4Q17 2 24 9Q31 2 46 4V34Q31 32 24 38V9"/></svg>
    DocWise AI</div>""", unsafe_allow_html=True, width="content")
    with st.container(key="add", width=188):
        uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True,
                               label_visibility="collapsed", key=f"upload_{ss.get('batch', 0)}")

    for d in docs:
        did = d["doc_id"]
        ready = d["status"] == "indexed"
        with st.container(key="card_" + did, horizontal=True, vertical_alignment="center", width="content"):
            ss.selected[did] = st.checkbox(
                d["filename"] if ready else d["filename"] + " · " + d["status"],
                value=ready, disabled=not ready, key="sel_" + did, width="content")
            st.button("×", key="rm_" + did, help="Remove document", on_click=remove, args=(did,))
    st.button("Clear chat", key="clear", on_click=clear_chat)

if uploads:
    errors = []
    for number, up in enumerate(uploads, 1):
        label = f"{number}/{len(uploads)} · {up.name}" if len(uploads) > 1 else up.name
        bar = st.progress(0.0, text=f"Validating PDF · {label}")

        def show_progress(stage, fraction):
            bar.progress(fraction, text=f"{int(fraction * 100)}% · {stage} · {label}")

        try:
            rec = client.upload(up.getvalue(), up.name, progress=show_progress)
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
    "Figures": ("graph", "Describe the main charts or graphs: what they show, axes, units and trends."),
    "Summary": ("summarize", "Give me a short summary of the selected documents."),
    "Compare": ("compare", "Compare the selected documents: key topics, main figures and conclusions."),
    "Tables": ("tables", "Extract the main tables from the selected documents."),
}


def choose(label):
    ss.pending = modes[label]


ready_docs = {d["doc_id"]: d for d in docs if d["status"] == "indexed"}
ss.setdefault("zoom", 100)
ss.setdefault("focus", None)
if ss.get("active") not in ready_docs:
    ss.active = next(iter(ready_docs), None)
    ss.number = 1
    ss.focus = None


def jump(c):
    if c and c["doc_id"] in ready_docs:
        ss.active = c["doc_id"]
        ss.number = c["page_start"]
        ss.focus = c


def change_page(step):
    ss.number += step


def switch():
    jump(dict(doc_id=ss.picker, page_start=1))


def scale(delta):
    ss.zoom = max(50, min(250, ss.zoom + delta))


left, right = st.columns(2, gap="medium")
with right, st.container(key="ask", border=True):
    st.markdown("## Ask DocWise")
    icons = [":material/bar_chart:", ":material/notes:", ":material/compare_arrows:", ":material/table_chart:"]
    with st.container(key="actions", horizontal=True):
        for label in ("Summary", "Tables", "Figures", "Compare"):
            st.button(label, key="act_"+label, icon=icons[list(modes).index(label)],
                      on_click=choose, args=(label,), disabled=not selected_ids)
    chat = st.container(key="history", height=510)
    prompt = st.chat_input("Ask a question", key="question", disabled=not selected_ids)
    action = None
    if ss.pending:
        action, prompt = ss.pending
        ss.pending = None
    if prompt and selected_ids:
        if action == "compare" and len(selected_ids) < 2:
            chat.warning("Select at least two documents to compare.")
        else:
            with chat, st.spinner("Checking selected pages…"):
                try:
                    data = client.chat(prompt, selected_ids, ss.conv_id, action)
                except Exception:
                    data = {"answer": "Request failed. Please check your selection and try again.", "status": "error"}
            ss.messages.extend([{"role": "user", "content": prompt}, {"role": "assistant", "data": data}])
            jump(target(data, [ready_docs[k] for k in selected_ids]))
    with chat:
        if not ss.messages:
            st.markdown("### Ask anything about your documents")
            st.caption("Select PDFs in the header to set the search scope. Click a source to open its page.")
        for i in reversed(range(0, len(ss.messages), 2)):
            with st.container(key=f"turn_{i}"):
                st.markdown(f'<div class="question">{escape(ss.messages[i]["content"])}</div>', unsafe_allow_html=True)
                with st.container(key=f"reply_{i}", border=True):
                    render_answer(ss.messages[i+1]["data"], client, i, jump)
        if not info["live"]:
            st.caption("Offline · Document excerpts and calculations. Live chart interpretation is unavailable.")

with left, st.container(key="reader", border=True):
    doc = ready_docs.get(ss.active)
    total = doc["n_pages"] if doc else 0
    with st.container(key="toolbar", horizontal=True, vertical_alignment="center"):
        st.markdown("## Document", width="stretch")
        st.button("−", key="minus", help="Zoom out", on_click=scale, args=(-25,), disabled=not doc or ss.zoom<=50)
        st.markdown(f"**{ss.zoom}%**", width="content")
        st.button("+", key="plus", help="Zoom in", on_click=scale, args=(25,), disabled=not doc or ss.zoom>=250)
        st.button("❮", key="prev", help="Previous page", on_click=change_page, args=(-1,), disabled=not doc or ss.number<=1)
        st.markdown(f"**{ss.number if doc else 0} / {total}**", width="content")
        st.button("❯", key="next", help="Next page", on_click=change_page, args=(1,), disabled=not doc or ss.number>=total)
    if len(ready_docs)>1:
        ss.picker = ss.active
        st.selectbox("Visible PDF", list(ready_docs), format_func=lambda k: ready_docs[k]["filename"],
                     key="picker", on_change=switch, label_visibility="collapsed")
    if doc:
        import base64
        c = ss.focus or {}
        text = c.get("excerpt","") if (c.get("doc_id"),c.get("page_start")) == (ss.active,ss.number) else ""
        cache_key = (ss.active, ss.number, ss.zoom, text)
        try:
            if ss.get("last_page") != cache_key:
                png = (client.reader_image(ss.active, ss.number, text, ss.zoom)
                       if hasattr(client,"reader_image") else client.page_image(ss.active, ss.number))
                ss.picture = base64.b64encode(png).decode()
                ss.last_page = cache_key
            with st.container(key=f"paper_{ss.active}_{ss.number}"):
                st.markdown(f'<div class="paper"><img alt="PDF page {ss.number}" style="width:{ss.zoom}%" src="data:image/png;base64,{ss.picture}"></div>',unsafe_allow_html=True)
        except Exception:
            st.warning("Could not render this page. Try another page or PDF.")
    else:
        st.markdown('<div class="empty">Upload a PDF to start reading.</div>',unsafe_allow_html=True)
        if info["live"]:
            st.caption("Selected text and page images may be sent to the configured AI provider.")

@st.cache_data(ttl=30, show_spinner=False)
def deployed_commit():
    """ZIP installations and some hosted builds have no Git metadata."""
    if (ROOT / ".git").exists():
        try:
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                          text=True, timeout=2, stderr=subprocess.DEVNULL).strip()
            if len(sha) == 40 and all(ch in "0123456789abcdef" for ch in sha):
                return sha
        except (OSError, subprocess.SubprocessError):
            pass
    return None


with st.expander("About Project"):
    st.write("DocWise AI · Multimodal Document Analysis using RAG · Mamta Kumari and Umang Kumar")
    engine = getattr(getattr(client, "svc", None), "engine", None)
    st.caption(f"{info['provider']} · {info['model']} · {client.mode} · Grounding revision {getattr(engine, 'grounding_revision', 'unknown')} · Reader")
    if client.mode == "local-service":
        if client.svc.visual_analyser() is None:
            st.caption("Visual analysis on demand only")
        else:
            st.caption("Visual analysis enabled during upload")
        if doc and "total_s" in doc["timings"]:
            st.caption(f"Selected PDF indexed in {doc['timings']['total_s']:.2f} s · "
                       f"{doc['n_pages']} pages · {doc['n_chunks']} chunks · {doc['n_tables']} tables")
    if commit := deployed_commit():
        st.caption(f"Reader commit {commit}")
    st.caption("PyMuPDF → recursive chunks → FAISS + BM25 → rank fusion → reranking → verified answers")
with st.expander("Model Performance & Evaluation"):
    evaluation.compact(client.experiments())
    if st.toggle("Full evaluation"):
        evaluation.full(client.experiments())
