from concurrent.futures import ThreadPoolExecutor

import pymupdf
import pytest

from frontend.reader import matches, render, target


def test_statement_locations_are_exact_and_ephemeral(tmp_path):
    file = tmp_path / "sample.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((210, 50), "2023")
        page.insert_text((310, 50), "2024")
        page.insert_text((40, 100), "Net sales")
        page.insert_text((210, 100), "4,222")
        page.insert_text((310, 100), "5,333")
        text = "Net sales | 2024: $5,333 million"
        assert len(matches(page, text)) == 3
        assert not matches(page, "Net sales | 2023: $5,333,000 million")
        assert not matches(page, "A sentence that does not appear on the page.")
        pdf.save(file)
    original = file.read_bytes()
    assert render(file, 1, text) != render(file, 1)
    assert file.read_bytes() == original


def test_unique_passage():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        line = "The bird survey was conducted in early spring."
        page.insert_text((50, 50), line)
        assert len(matches(page, line)) == 1
        page.insert_text((50, 90), line)
        assert not matches(page, line)


def test_navigation_uses_id_and_never_guesses_duplicate_filenames():
    docs = [dict(doc_id=k, filename="same.pdf") for k in ("a", "b")]
    c = dict(doc_id="b", page_start=4)
    assert target({"citations": [c]}, docs) == c
    assert target({"citations": [c]}, docs[:1]) is None
    assert target({"tables": [{"filename": "same.pdf", "page": 3}]}, docs) is None


@pytest.mark.models
def test_actual_result_scores_and_generator_inputs(isolated_settings, pdfs, scripted_llm, monkeypatch):
    from docwise.retrieval.retriever import HybridRetriever
    from docwise.pipeline.service import DocWiseService
    from docwise.storage.workspace import Workspace

    service = DocWiseService(Workspace("reader01"), llm=scripted_llm)
    service.upload(pdfs["education"].read_bytes(), "edu.pdf")
    original = HybridRetriever.retrieve
    seen = []

    def capture(self, *args, **kwargs):
        hits = original(self, *args, **kwargs)
        seen.append(hits)
        return hits

    monkeypatch.setattr(HybridRetriever, "retrieve", capture)
    answer = service.chat("What is the scholarship eligibility?")
    trace = answer["observations"]
    pools = [e["pool"] for e in trace if "pool" in e]
    assert len(pools) == len(seen) == 1
    for hit in seen[0]:
        entry = next(e for e in pools[0] if e["chunk_id"] == hit.chunk.chunk_id)
        assert entry["text"] == hit.chunk.text
        for key in ("dense_score", "bm25_score", "rrf_score", "rerank_score"):
            assert entry[key] == getattr(hit, key)
    inputs = next(e["inputs"] for e in trace if e["stage"] == "Answer generation")
    assert inputs and answer["citations"]
    assert all(any(row["text"] in call["prompt"] for call in scripted_llm.calls) for row in inputs)
    assert service.chat("Extract tables", action="tables")["observations"] is not trace


def test_concurrent_sessions(isolated_settings, pdfs, monkeypatch):
    from frontend.client import LocalClient
    from docwise.config import reset_settings_cache
    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("DOCWISE_RERANK", "false")
    reset_settings_cache()
    clients = [LocalClient("parallel01"), LocalClient("parallel02")]
    files = [pdfs["annual_report"], pdfs["education"]]

    def process(i):
        client = clients[i]
        doc = client.upload(files[i].read_bytes(), files[i].name)
        assert client.reader_image(doc["doc_id"], 1, "", 100).startswith(b"\x89PNG")
        return doc

    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(process, [0, 1]))
    assert records[0]["n_tables"] == 1
    for i, client in enumerate(clients):
        assert [d["filename"] for d in client.documents()] == [files[i].name]
        client.remove(records[i]["doc_id"])
        assert not client.svc.ws.indexed_doc_ids()
