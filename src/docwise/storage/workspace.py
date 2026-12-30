"""Session-isolated document workspace.

Each session (browser session / API workspace id) gets its own directory, documents, chunks and
indexes. Nothing is shared between sessions, so one user's documents can never be retrieved in
another user's conversation. Removing a document rebuilds the indexes from the remaining
documents' cached vectors, guaranteeing the removed content is no longer retrievable.
"""
from __future__ import annotations

import json
import logging
import pickle
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from inspect import signature
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from docwise.chunking.chunkers import ChunkingConfig, get_token_counter, make_chunker
from docwise.config import get_settings
from docwise.embeddings.encoder import Embedder, get_embedder
from docwise.ingestion.pdf_parser import PDFParser
from docwise.ingestion.validator import PDFValidationError, validate_pdf
from docwise.preprocessing.cleaner import clean_document
from docwise.retrieval.retriever import ChunkCorpus
from docwise.types import Chunk, ParsedDocument

log = logging.getLogger(__name__)
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


@dataclass
class DocRecord:
    doc_id: str
    filename: str
    sha256: str
    n_pages: int
    size_bytes: int
    status: str = "queued"            # queued | processing | indexed | failed
    progress: float = 0.0
    message: str = ""
    n_chunks: int = 0
    n_tables: int = 0
    n_visual_pages: int = 0
    visual_stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    added_at: float = field(default_factory=time.time)

    def public(self) -> dict:
        return dict(self.__dict__)


class Workspace:
    def __init__(self, session_id: Optional[str] = None, root: Optional[Path] = None,
                 embedding_key: Optional[str] = None, chunking: Optional[ChunkingConfig] = None,
                 persist: bool = True):
        s = get_settings()
        self.session_id = session_id or uuid.uuid4().hex
        if not _SAFE_ID.match(self.session_id):
            raise ValueError("invalid session id")
        self.root = Path(root) if root else s.path("app", "data_dir")
        self.dir = self.root / self.session_id
        self.persist = persist
        self.lexical_only = s["retrieval"]["mode"] == "bm25"
        self.embedding_key = embedding_key or s["retrieval"]["embedding_model"]
        ch = s["chunking"]
        self.chunking = chunking or ChunkingConfig(strategy=ch["strategy"], chunk_size=ch["chunk_size_tokens"],
                                                   overlap=ch["chunk_overlap_tokens"],
                                                   table_rows_per_chunk=ch["table_rows_per_chunk"])
        self.records: dict[str, DocRecord] = {}
        self.docs: dict[str, ParsedDocument] = {}
        self.chunks: dict[str, list[Chunk]] = {}
        self.vectors: dict[str, Optional[np.ndarray]] = {}
        self._lock = threading.RLock()
        self._corpus: Optional[ChunkCorpus] = None
        self.parser = PDFParser.from_settings(s)
        if persist:
            (self.dir / "files").mkdir(parents=True, exist_ok=True)
            self._load()

    # ------------------------------------------------------------------ properties
    @property
    def embedder(self) -> Embedder:
        return get_embedder(self.embedding_key)

    @property
    def corpus(self) -> ChunkCorpus:
        with self._lock:
            if self._corpus is None:
                self._rebuild()
            return self._corpus

    def pdf_path(self, doc_id: str) -> Path:
        return self.dir / "files" / f"{doc_id}.pdf"

    def indexed_doc_ids(self) -> set[str]:
        return {d for d, r in self.records.items() if r.status == "indexed"}

    # ------------------------------------------------------------------ add / remove
    def register(self, data: bytes, filename: str) -> tuple[DocRecord, bool]:
        """Validate + store an upload. Returns (record, is_new). Duplicates (same SHA-256) are not re-processed."""
        s = get_settings()
        safe_name = Path(filename).name[:200]
        v = validate_pdf(data, safe_name, s["app"]["max_upload_mb"], s["app"]["max_pages_per_document"])
        with self._lock:
            existing = self.records.get(v.doc_id)
            if existing and existing.status in ("indexed", "processing", "queued"):
                return replace(existing, message="duplicate upload – this file is already in the workspace"), False
            if len([r for r in self.records.values() if r.status != "failed"]) >= s["app"]["max_files_per_session"]:
                raise PDFValidationError("too_many_files", "maximum number of documents for this session reached")
            rec = DocRecord(doc_id=v.doc_id, filename=safe_name, sha256=v.sha256, n_pages=v.n_pages,
                            size_bytes=v.size_bytes, status="queued", warnings=list(v.warnings))
            path = self.pdf_path(v.doc_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.records[v.doc_id] = rec
            self._save_manifest()
        return rec, True

    def process(self, doc_id: str, progress: Optional[Callable[[str, float], None]] = None,
                visual_analyser: Optional[Callable] = None) -> DocRecord:
        with self._lock:
            rec = self.records[doc_id]
            if rec.status == "processing":
                return rec
            rec.status = "processing"
            rec.visual_stats = {}
        try:
            self._process(rec, self.pdf_path(doc_id), progress, visual_analyser)
        except Exception as e:  # noqa: BLE001
            rec.status, rec.message = "failed", "Processing failed. Check PDF format and model availability."
            log.error("processing failed (%s)", type(e).__name__)
            self._save_manifest()
            raise
        return rec

    def add_pdf(self, data: bytes, filename: str, progress: Optional[Callable[[str, float], None]] = None,
                visual_analyser: Optional[Callable] = None) -> DocRecord:
        """Validate, store, parse, chunk, embed and index one PDF (synchronously)."""
        rec, is_new = self.register(data, filename)
        if not is_new:
            return rec
        return self.process(rec.doc_id, progress, visual_analyser)

    def _process(self, rec: DocRecord, path: Path, progress, visual_analyser) -> None:
        t0 = time.perf_counter()

        def p(stage, frac):
            rec.progress, rec.message = frac, stage
            if progress:
                progress(stage, frac)

        # Percentages are stage weights. The counters advance only on completed work.
        timing = {"ocr_s": 0.0}
        p(f"Parsing PDF · 0/{rec.n_pages} pages", 0.02)
        doc = self.parser.parse(
            path, filename=rec.filename, doc_id=rec.doc_id, sha256=rec.sha256, timings=timing,
            progress=lambda i, n: p(f"Parsing PDF · {i}/{n} pages", 0.02 + 0.43 * i / n),
            ocr_progress=lambda i, n: p(f"OCR on page {i}/{n}", 0.02 + 0.43 * (i - 1) / n))
        t_parse = time.perf_counter()
        timing["parse_s"] = t_parse - t0 - timing["ocr_s"]
        p("Cleaning text and repeated headers", 0.45)
        clean_document(doc, get_settings()["ingestion"]["header_footer_min_ratio"])
        t_clean = time.perf_counter()
        timing["clean_s"] = t_clean - t_parse
        if visual_analyser is not None:
            p("Checking cached visual descriptions", 0.46)

            def visual_progress(page, i, n):
                p(f"Analysing visual page {page} · {i + 1}/{n}", 0.46 + 0.09 * i / n)

            # Older workspace clients supply two-argument analysis hooks.
            options = {"progress": visual_progress} if "progress" in signature(visual_analyser).parameters else {}
            rec.visual_stats = visual_analyser(doc, path, **options)
        t_vis = time.perf_counter()
        timing["visual_s"] = t_vis - t_clean if visual_analyser else 0.0
        p("Preparing tokenizer", 0.55 if visual_analyser else 0.46)
        tc = get_token_counter(None if self.lexical_only else self.embedder.model_id)
        t_tok = time.perf_counter()
        timing["tokenizer_s"] = t_tok - t_vis
        p("Chunking text, tables and figures", 0.56)
        chunks = make_chunker(self.chunking, tc).chunk(doc)
        t_chunk = time.perf_counter()
        timing["chunk_s"] = t_chunk - t_tok
        vecs = None
        if not self.lexical_only:
            encoder = self.embedder
            options = {}
            if chunks and isinstance(encoder, Embedder):
                p(f"Loading embedding model · {self.embedding_key}", 0.59)
                _ = encoder.model  # cached across uploads
                options = dict(lengths=[c.n_tokens for c in chunks], progress=lambda i, n: p(
                    f"Embedding · {i}/{n} chunks", 0.60 + 0.36 * i / n))
            t_model = time.perf_counter()
            timing["model_s"] = t_model - t_chunk
            p(f"Embedding · 0/{len(chunks)} chunks", 0.60)
            vecs = encoder.encode_passages([c.text for c in chunks], **options)
            timing["embed_s"] = time.perf_counter() - t_model
        else:
            timing["model_s"] = timing["embed_s"] = 0.0

        p("Building BM25 index" if self.lexical_only else "Building FAISS and BM25 indexes", 0.97)
        with self._lock:
            if self.records.get(rec.doc_id) is not rec:
                return  # removed or replaced while processing
            started = time.perf_counter()
            self.docs[rec.doc_id] = doc
            self.chunks[rec.doc_id] = chunks
            self.vectors[rec.doc_id] = vecs
            try:
                self._rebuild(incoming=rec.doc_id)
                timing["index_s"] = time.perf_counter() - started
                if self.persist:
                    p("Saving document and vectors", 0.99)
                    with open(self.dir / f"{rec.doc_id}.pkl", "wb") as f:
                        pickle.dump({"doc": doc, "chunks": chunks, "vectors": vecs, "embedding": self.embedding_key,
                                     "chunking": self.chunking.__dict__}, f)
            except Exception:
                self._corpus = None
                self.docs.pop(rec.doc_id, None)
                self.chunks.pop(rec.doc_id, None)
                self.vectors.pop(rec.doc_id, None)
                raise
            rec.n_chunks, rec.n_tables, rec.n_visual_pages = len(chunks), doc.n_tables, doc.n_visual_pages
            rec.warnings = list(dict.fromkeys(rec.warnings + doc.warnings))
            timing["total_s"] = time.perf_counter() - t0
            rec.timings = {k: round(v, 4) for k, v in timing.items()}
            rec.status, rec.progress, rec.message = "indexed", 1.0, "indexed"
            self._save_manifest()
        if progress:
            progress("Indexed", 1.0)

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.records:
                return False
            self.records.pop(doc_id)
            self.docs.pop(doc_id, None)
            self.chunks.pop(doc_id, None)
            self.vectors.pop(doc_id, None)
            self._corpus = None
            for p in (self.dir / f"{doc_id}.pkl", self.pdf_path(doc_id)):
                p.unlink(missing_ok=True)
            self._save_manifest()
        return True

    def clear(self) -> None:
        for d in list(self.records):
            self.remove(d)

    def destroy(self) -> None:
        self.clear()
        shutil.rmtree(self.dir, ignore_errors=True)

    # ------------------------------------------------------------------ index
    def _rebuild(self, incoming=None) -> None:
        ids = [d for d in self.records if (d == incoming or self.records[d].status == "indexed") and d in self.chunks]
        chunks = [c for d in ids for c in self.chunks[d]]
        if self.lexical_only:
            from docwise.indexing.indexes import BM25Index
            self._corpus = ChunkCorpus(embedder=self.embedder, chunks=chunks,
                                       bm25=BM25Index([c.text for c in chunks]))
            return
        if not ids:
            vecs = np.zeros((0, self.embedder.dim), "float32")
        elif len(ids) == 1:
            vecs = self.vectors[ids[0]]
        else:
            vecs = np.vstack([self.vectors[d] for d in ids])
        self._corpus = ChunkCorpus(embedder=self.embedder).build(chunks, vectors=vecs)

    # ------------------------------------------------------------------ persistence
    def _save_manifest(self) -> None:
        if not self.persist:
            return
        (self.dir / "manifest.json").write_text(json.dumps({d: r.public() for d, r in self.records.items()}, indent=1))

    def _load(self) -> None:
        m = self.dir / "manifest.json"
        if not m.exists():
            return
        for d, r in json.loads(m.read_text()).items():
            pk = self.dir / f"{d}.pkl"
            if r.get("status") != "indexed" or not pk.exists():
                continue
            with open(pk, "rb") as f:
                blob = pickle.load(f)  # only files this application wrote itself
            if (blob.get("embedding") != self.embedding_key or (blob["vectors"] is None) != self.lexical_only
                    or blob.get("chunking") != self.chunking.__dict__):
                continue  # stale index from another embedding model – needs re-upload
            self.records[d] = DocRecord(**r)
            self.docs[d], self.chunks[d], self.vectors[d] = blob["doc"], blob["chunks"], blob["vectors"]

    def stats(self) -> dict:
        recs = [r for r in self.records.values() if r.status == "indexed"]
        return {"documents": len(recs), "pages": sum(r.n_pages for r in recs), "chunks": sum(r.n_chunks for r in recs),
                "tables": sum(r.n_tables for r in recs), "visual_pages": sum(r.n_visual_pages for r in recs)}


class WorkspaceRegistry:
    """Process-wide map session_id -> Workspace (used by FastAPI and Streamlit)."""

    def __init__(self):
        self._ws: dict[str, Workspace] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str, create: bool = True) -> Workspace:
        with self._lock:
            if session_id not in self._ws:
                if not create:
                    raise KeyError(session_id)
                self._ws[session_id] = Workspace(session_id)
            return self._ws[session_id]

    def drop(self, session_id: str) -> None:
        with self._lock:
            ws = self._ws.pop(session_id, None)
        if ws:
            ws.destroy()


REGISTRY = WorkspaceRegistry()
