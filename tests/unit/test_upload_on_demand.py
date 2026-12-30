"""Offline regression tests for the default upload policy. No API key or weights."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz

from docwise.generation.llm import LLMProvider, LLMResponse
from docwise.pipeline.service import DocWiseService
from docwise.storage.workspace import Workspace


class RecordingProvider(LLMProvider):
    is_live = True
    model = "local-recording-test"

    def __init__(self):
        self.calls = []

    def generate(self, prompt, **kwargs):
        images = kwargs.get("images") or []
        self.calls.append(images)
        text = '{"has_visual": false}' if kwargs.get("json_mode") else "Monthly sales increased [S1]."
        return LLMResponse(text=text, model=self.model, images_sent=len(images))


def chart_report(count=2):
    with fitz.open() as pdf:
        for i in range(count):
            page = pdf.new_page()
            page.insert_text((60, 70), f"Figure {i+1}. Monthly sales increased over the reporting period.")
            for x in range(32):
                page.draw_rect(fitz.Rect(60+x*12, 380-x*6, 69+x*12, 400), fill=(0, 0, 1))
        return pdf.tobytes()


class TestUploadOnDemand(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("DOCWISE_MAX_VISUAL_PAGES", None)
        self.ws = Workspace(root=Path(tmp.name))
        self.ws.lexical_only = True
        self.llm = RecordingProvider()

    def test_no_provider_on_upload_but_graph_sends_page_on_demand(self):
        svc = DocWiseService(self.ws, self.llm)
        events = []
        result = svc.upload(chart_report(), "sales.pdf", lambda stage, frac: events.append(stage))
        self.assertEqual(result["status"], "indexed")
        self.assertEqual(result["n_visual_pages"], 2)
        self.assertTrue(result["n_chunks"])
        self.assertEqual(self.llm.calls, [])
        self.assertNotIn("analysing visual pages", events)
        answer = svc.engine.analyse_graph("Explain the chart on page 2", {result["doc_id"]})
        self.assertEqual(answer.retrieval_debug.get("page_images_sent"), [result["doc_id"] + ":2"])
        self.assertTrue(any(image.startswith(b"\x89PNG") for batch in self.llm.calls for image in batch))

    def test_disabled_or_invalid_budget_skips_analyser(self):
        for limit in ("0", "-1", "", "oops"):
            with self.subTest(limit=limit):
                os.environ["DOCWISE_MAX_VISUAL_PAGES"] = limit
                self.assertIsNone(DocWiseService(self.ws, self.llm).visual_analyser())

    def test_explicit_opt_in_is_bounded(self):
        os.environ["DOCWISE_MAX_VISUAL_PAGES"] = "1"
        svc = DocWiseService(self.ws, self.llm)
        svc.upload(chart_report(), "opt-in.pdf")
        self.assertEqual(len(self.llm.calls), 1)
        self.llm.is_live = False
        self.assertIsNone(svc.visual_analyser())

    def test_progress_and_cache_are_per_document(self):
        os.environ["DOCWISE_MAX_VISUAL_PAGES"] = "2"
        svc = DocWiseService(self.ws, self.llm)
        events = []
        data = chart_report(4)
        rec, _ = self.ws.register(data, "cached.pdf")
        svc._cache.put(rec.sha256, 2, self.llm.model, {"has_visual": False})
        self.ws.process(rec.doc_id, lambda s, f: events.append((s, f)), svc.visual_analyser())
        self.assertEqual(len(self.llm.calls), 2)
        self.assertEqual(rec.visual_stats["cached"], 1)
        self.assertEqual(rec.visual_stats["skipped"], 1)
        self.assertEqual([s for s, _ in events if s.startswith("Analysing")],
                         ["Analysing visual page 1 · 1/2", "Analysing visual page 3 · 2/2"])
        self.assertEqual(events[-1], ("Indexed", 1.0))
        self.assertTrue(all(a[1] <= b[1] for a, b in zip(events, events[1:])))
        self.assertTrue(svc.upload(data, "duplicate.pdf")["duplicate"])
        self.assertEqual(len(self.llm.calls), 2)
        self.assertTrue(svc.remove(rec.doc_id))
        self.assertFalse(self.ws.pdf_path(rec.doc_id).exists())
        self.assertFalse(self.ws.corpus.chunks)
        self.assertIsNone(svc._cache.get(rec.sha256, 2, self.llm.model))
        self.assertFalse(svc.upload(data, "reupload.pdf")["duplicate"])
        self.assertEqual(len(self.llm.calls), 4)

    def test_ocr_only_on_sparse_pages(self):
        with fitz.open() as pdf:
            pdf.new_page().insert_text((50, 60), "Text layer that is long enough to avoid the OCR fallback.")
            pdf.new_page()
            data = pdf.tobytes()
        self.ws.parser.ocr_enabled = True
        events = []
        with patch.object(fitz.Page, "get_textpage_ocr", autospec=True,
                          side_effect=lambda page, **kw: page.get_textpage()) as ocr:
            rec = self.ws.add_pdf(data, "scan.pdf", lambda s, f: events.append(s))
        self.assertEqual(ocr.call_count, 1)
        self.assertEqual([s for s in events if s.startswith("OCR")], ["OCR on page 2/2"])
        self.assertTrue(self.ws.docs[rec.doc_id].pages[1].ocr_used)
        self.assertIn("ocr_s", rec.timings)

    def test_no_reparse_on_duplicate_or_reload(self):
        from docwise.chunking.chunkers import ChunkingConfig

        data = chart_report()
        # Use the same lexical mode for reload even on a hybrid host.
        from docwise.config import get_settings
        with patch.dict(get_settings()["retrieval"], mode="bm25"):
            svc = DocWiseService(self.ws, self.llm)
            doc_id = svc.upload(data, "report.pdf")["doc_id"]
            reload = Workspace(session_id=self.ws.session_id, root=self.ws.root)
            with patch.object(reload.parser, "parse", side_effect=AssertionError):
                self.assertTrue(DocWiseService(reload, self.llm).upload(data, "same.pdf")["duplicate"])
            self.assertEqual(reload.indexed_doc_ids(), {doc_id})
            changed = Workspace(session_id=self.ws.session_id, root=self.ws.root,
                                chunking=ChunkingConfig(chunk_size=self.ws.chunking.chunk_size + 1))
            self.assertFalse(changed.indexed_doc_ids())

    def test_embedding_batches_keep_source_order_and_reuse_identical_text(self):
        import numpy as np
        from docwise.embeddings.encoder import Embedder

        encoder = Embedder()
        calls, completed = [], []

        def encode(texts, batch_size):
            calls.extend(texts)
            return np.array([[len(t)] * encoder.dim for t in texts], dtype="float32")

        with patch.object(encoder, "_encode", side_effect=encode):
            vecs = encoder.encode_passages(["ab", "abcd", "ab", "a"], batch_size=2,
                                           lengths=[2, 4, 2, 1], progress=lambda i, n: completed.append((i, n)))
        self.assertEqual(calls, ["abcd", "ab", "a"])
        self.assertEqual(completed, [(3, 4), (4, 4)])
        self.assertEqual(vecs[:, 0].tolist(), [2, 4, 2, 1])

    def test_line_detector_skips_only_non_grid_pages(self):
        from docwise.ingestion.pdf_parser import _needs_table_search

        with fitz.open() as pdf:
            page = pdf.new_page()
            self.assertFalse(_needs_table_search(page, []))
            page.draw_rect(fitz.Rect(10, 10, 250, 250))
            page.draw_line((20, 100), (240, 100))
            self.assertFalse(_needs_table_search(page, page.get_drawings()))
            page.draw_line((120, 10), (120, 250))
            self.assertTrue(_needs_table_search(page, page.get_drawings()))
            page.set_rotation(90)
            self.assertTrue(_needs_table_search(page, []))

    def test_images_keep_adjacent_captions_in_distinct_blocks(self):
        with fitz.open() as pdf:
            page = pdf.new_page()
            page.insert_text((50, 100), "Figure one")
            image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 2, 2), False)
            image.clear_with(120)
            page.insert_image(fitz.Rect(200, 60, 305, 140), pixmap=image)
            page.insert_text((50, 113), "Figure two")
            data = pdf.tobytes()
        self.ws.parser.ocr_enabled = False
        parsed = self.ws.parser.parse(data).pages[0]
        self.assertEqual([block["text"] for block in parsed.blocks], ["Figure one", "Figure two"])
        self.assertEqual(len(parsed.images), 1)

    def test_existing_two_argument_visual_hook(self):
        rec = self.ws.add_pdf(chart_report(), "custom.pdf",
                              visual_analyser=lambda doc, path: {"pages": doc.n_visual_pages})
        self.assertEqual(rec.visual_stats, {"pages": 2})

    def test_failed_index_is_never_reported_as_ready(self):
        events = []
        data = chart_report()
        with patch.object(self.ws, "_rebuild", side_effect=RuntimeError("index unavailable")):
            with self.assertRaises(RuntimeError):
                self.ws.add_pdf(data, "retry.pdf", lambda s, f: events.append(f))
        self.assertNotIn(1.0, events)
        self.assertFalse(self.ws.indexed_doc_ids())
        self.assertFalse(self.ws.corpus.chunks)
        rec = self.ws.add_pdf(data, "retry.pdf")
        self.assertEqual(rec.status, "indexed")
        self.assertTrue(self.ws.corpus.chunks)
