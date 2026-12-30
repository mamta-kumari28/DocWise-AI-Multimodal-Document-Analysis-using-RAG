"""Rendering of one assistant answer: text, calculation, tables, page previews and collapsible evidence."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from docwise.preprocessing.tables import parse_number


def _calc_box(calc: dict) -> None:
    if not calc:
        return
    if not calc.get("used"):
        st.markdown(f"<div class='dw-warn'>A calculation was proposed but not used: operands could not be verified "
                    f"in the evidence.</div>", unsafe_allow_html=True)
        return
    ops = " · ".join(f"{html.escape(str(o['label']))} = {o['value']} {html.escape(str(o.get('unit') or ''))} "
                     f"({html.escape(str(o.get('source_id', '')))}{' ✓' if o.get('verified') else ''})" for o in calc.get("operands", []))
    st.markdown(f"<div class='dw-calc'><div class='h'>Calculation (Python, validated)</div>"
                f"{html.escape(calc['formula'])}<br><b>{html.escape(calc['calculation'])}</b>"
                f"<div class='dw-sub'>{ops}</div></div>", unsafe_allow_html=True)


def _table_with_chart(md_rows: list, header: list, key: str) -> None:
    width=max([len(header),*(len(row) for row in md_rows)])
    names=[]
    for i in range(width):
        name=header[i] if i<len(header) and header[i] else f"Column {i+1}"
        while name in names:name+="*"
        names.append(name)
    df = pd.DataFrame([row+[""]*(width-len(row)) for row in md_rows],columns=names)
    st.caption(f"{len(df)} rows · {len(names)} columns · scroll to view all cells")
    # Spreadsheet programs can execute untrusted PDF cells as formulas.
    st.download_button("Download complete table",df.to_json(orient="split",force_ascii=False,index=False),file_name="table.json",mime="application/json",key=f"download_{key}")
    st.dataframe(df, width="stretch", hide_index=True)
    # optional quick chart for numeric tables (values are the extracted cell values, not estimates)
    if len(df.columns) >= 2 and len(df) >= 2 and "Source" not in df.columns:
        num = df.iloc[:, 1:].map(lambda c: parse_number(str(c)))
        numeric_cols = [c for c in num.columns if num[c].notna().mean() > 0.7]
        if numeric_cols and st.toggle("Plot numeric columns", key=f"plot_{key}"):
            chart = num[numeric_cols].copy()
            chart.index = df.iloc[:, 0].astype(str)
            st.bar_chart(chart)


def render_answer(msg: dict, client, idx: int, jump) -> None:
    with st.container(key=f"response_{idx}"):
        st.markdown(msg.get("answer", ""))
    _calc_box(msg.get("calculation"))
    for w in msg.get("warnings", []):
        st.markdown(f"<div class='dw-warn'>⚠ {html.escape(w)}</div>", unsafe_allow_html=True)

    for t_i, t in enumerate(msg.get("tables") or []):
        where = f" · page {t['page']}" if t.get("page") else ""
        st.markdown(f"**{t.get('filename', '')}{where}** "
                    f"{'· ' + t['units'] if t.get('units') else ''}")
        if t.get("page") and t.get("doc_id"):
            st.button("Open table page", key=f"table_{idx}_{t_i}", on_click=jump,
                      args=(dict(doc_id=t["doc_id"], page_start=t["page"], excerpt=""),))
        if t.get("caption"):
            st.caption(t["caption"][:200])
        _table_with_chart(t["rows"], t["header"], f"{idx}_{t_i}")

    cits = msg.get("citations") or []
    for i, c in enumerate(cits):
        pages = str(c["page_start"])
        if c["page_end"] != c["page_start"]:
            pages += f"–{c['page_end']}"
        st.button(f"{c['filename']} · p. {pages} · {c['source_id']}", icon=":material/description:",
                  key=f"source_{idx}_{i}", help="Open source page",
                  on_click=jump, args=(c,))
    details(msg, idx, jump)


def chunk_view(rows, key, jump, ranking="Rank"):
    if not rows:
        return
    choice = st.selectbox("Inspect chunk", range(len(rows)), key=key, label_visibility="collapsed",
                          format_func=lambda i: f"{i+1} · {rows[i]['doc']} · {rows[i]['page']} · {rows[i]['chunk_id']}")
    r = rows[choice]
    st.text(r["chunk_id"])
    names = {"rank": ranking, "dense_score": "Semantic", "bm25_score": "BM25",
             "rrf_score": "RRF", "rerank_score": "Cross-encoder"}
    st.caption(" · ".join(f"{v} {r[k]}" for k, v in names.items() if r.get(k) is not None))
    st.text(r["text"])
    if r.get("doc_id") and r.get("page_start"):
        st.button("Open page", key="go_"+key, on_click=jump, args=(dict(r, excerpt=r["text"]),))


def details(msg, idx, jump):
    events = msg.get("observations", [])
    with st.expander("View Retrieved Evidence"):
        pools = [e for e in events if "pool" in e]
        if not pools:
            st.caption("No ranked search pool recorded for this turn.")
        for n, event in enumerate(pools, 1):
            st.write(f"**Search {n} · {event['count']} candidates before reranking**")
            st.text(event["query"])
            chunk_view(event["pool"], f"pool_{idx}_{n}", jump, "Initial rank")
        rows = msg.get("evidence", [])
        st.write(f"**Final evidence · {len(rows)}**")
        chunk_view(rows, f"selected_{idx}", jump, "Evidence order / rank")
        for n, e in enumerate(events):
            if e.get("inputs"):
                st.write(f"**{e['stage']} · {len(e['inputs'])} inputs · {e['model']}**")
                chunk_view(e["inputs"], f"inputs_{idx}_{n}", jump)
        st.write("**Cited in this answer**")
        if not msg.get("citations"):
            st.caption("No source markers returned.")
        for c in msg.get("citations", []):
            st.text(f"{c['source_id']} · {c['filename']} · p. {c['page_start']} · {c['chunk_id']}")
            st.text(c["excerpt"])
            if c.get("table_markdown"):
                st.markdown(c["table_markdown"])
        st.caption("Scores are raw model or search values. An absent score means it was unavailable.")
    with st.expander("How the answer was generated"):
        st.text(msg.get("question", ""))
        for i, e in enumerate(events, 1):
            fields = [f"{k.replace('_',' ')} {v}" for k,v in e.items()
                      if k not in ("stage","inputs","pool","returned","ms","live","query","provider")]
            if "ms" in e:
                fields.append(f"{e['ms']:.2f} ms")
            st.write(f"{i}. **{e['stage']}** · " + " · ".join(fields))
            if e.get("query"):
                st.text(e["query"])
            if e.get("returned"):
                st.caption(" → ".join(e["returned"]))
        st.write("Final status", msg.get("status"))
        if "elapsed_ms" in msg:
            st.caption(f"Total service time · {msg['elapsed_ms']} ms")
        debug = msg.get("retrieval_debug", {})
        for key in ("mode", "rewritten_query", "decision", "page_images_sent", "citation_check"):
            if key in debug:
                st.write(key.replace("_", " ").capitalize(), debug[key])
        if msg.get("timings_ms"):
            st.json(msg["timings_ms"], expanded=False)
        if msg.get("usage"):
            st.json(msg["usage"], expanded=False)
