# DocWise AI – Multimodal Document Analysis using RAG

[![Offline tests](https://github.com/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/actions/workflows/offline.yml/badge.svg)](https://github.com/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/actions/workflows/offline.yml)

A collaborative project by **Mamta Kumari and Umang Kumar**. The original MIT declaration is in
[pyproject.toml](pyproject.toml). The [source history](https://github.com/umang-kumar03/DocWise-AI-/tree/4255f978355c90fb2ffb81a19bee9df419a9417c) and both destination commits were merged without rebasing.

**[Open DocWise AI Reader](https://docwise-ai-mamta.streamlit.app/)** · [Deployment checks](https://github.com/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/actions/workflows/deployment.yml). See [deployment](#deployment).

![Reader navigating to cited figures on the original statement](docs/screenshots/reader/appleanswer.png)

Upload PDFs — financial reports, research papers, lecture notes, policies, manuals, regulatory reports — and work
with them in one chat: grounded Q&A with page citations, short/detailed/executive/section summaries, multi-PDF
comparison tables, table extraction, chart analysis (multimodal LLM) and safe numerical calculations. When the
evidence check fails, DocWise responds:

> The uploaded documents do not contain sufficient information to answer this question reliably.

No model is trained or fine-tuned. Pretrained encoders, a cross-encoder and Gemini Flash are used for inference only.

**Validation status** · [Live validation](docs/live_validation.md) · [Offline test log](experiments/cloud/pytest_offline.txt) · [Offline CI](https://github.com/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/actions) · [Interview guide](docs/interview_preparation.md)

## Reading and checking an answer

Use **Upload PDFs** to index one or more files. Check the header chips to choose the search scope.
The PDF selector controls the page you see independently. Use the arrows and zoom buttons to inspect a page.
Ask a question or use Summary, Tables, Figures or Compare. Click a citation to revisit the source, including citations in earlier turns.
Removing a document resets the conversation. Clear chat keeps the PDFs.

Upload detects figures locally. By default no pages go to a generative model until a question needs them.
To opt in to potentially billable descriptions at upload, set the server environment variable
`DOCWISE_MAX_VISUAL_PAGES` to a positive integer. It limits uncached pages per PDF. Missing, invalid,
zero or negative values disable this step, as does offline mode. On-demand charts still work with a live provider.
The bar shows weighted stages, with page and chunk counts, and reaches 100% after indexing.
OCR, complex tables and the first embedding model load can take longer than other stages.

**View Retrieved Evidence** shows original candidates, selected evidence, source text included in generation attempts and final citations.
The menus expose one chunk at a time. Raw scores have different scales. They are not probabilities.
**How the answer was generated** displays observations recorded during that request. Direct statement answers
can skip search and generation. Summary reduction consumes section summaries. The app never reruns retrieval for the trace.

The [revision 8 offline replay](docs/routing.md) used 31 PDFs and 225 prompts. Of 184 test prompts, 74 were answerable probes.
The reference page appeared in the first five for 73/74 (98.65%). Answer references matched for 64/74 (86.49%).
These are historical regression measurements on previously available PDFs. See the [saved metrics](experiments/routing/metrics.csv).
[Earlier live validation](docs/live_validation.md) used separate configurations. The Reader migration used no Gemini requests.

## Problem
Long PDFs mix prose, tables and charts. Keyword search misses paraphrases, embeddings miss exact numbers, LLMs alone
hallucinate figures and citations. DocWise combines lexical + semantic retrieval, reranking, an evidence-sufficiency
gate, a deterministic calculator and citation verification to help readers trace claims to their source pages.

## Features
- Multi-PDF upload with validation (type, size, page limit, encrypted, corrupted), SHA-256 duplicate detection,
  per-document status/progress, selection and removal; session-isolated workspaces.
- Text, table (PyMuPDF `find_tables`), image/chart page detection, OCR fallback (Tesseract, when installed),
  header/footer cleaning.
- Hybrid retrieval: BM25 + dense (MiniLM or BGE) fused by Reciprocal Rank Fusion, cross-encoder reranking.
- Grounded answers with `[S#]` citations (document + page), collapsible evidence and a technical view.
- Summaries (short, detailed, executive, key findings, chapter/section), hierarchical map-reduce for long documents.
- Comparison across documents with per-document citations.
- Safe calculator: % change, growth, CAGR, sum, average, difference, ratio, margin, max/min, median, std-dev; every
  operand must be found in the cited evidence (unit-aware); formula and calculation are shown. No `eval`/`exec`.
- Chart analysis: visual pages are sent as images to the multimodal LLM with exact-vs-approximate value rules.
- Follow-up questions (conversation-aware query rewriting), per-session conversation isolation.
- Streamlit single-workspace UI (layout A) + FastAPI backend sharing one core.

## Architecture
```
upload → validate → parse (text/tables/visual/OCR) → clean → chunk (recursive, tables, visuals)
       → embed (MiniLM/BGE) → FAISS IndexFlatIP + BM25
question → (rewrite follow-up) → dense top-30 + BM25 top-30 → RRF(k=60) → cross-encoder top-20 → top-6
        → sufficiency gate → [calculator] → [page images] → Gemini Flash → citation verification → answer
```
Details: [docs/architecture.md](docs/architecture.md).

## Models
| Role | Model | Notes |
|---|---|---|
| Dense embeddings (default) | `sentence-transformers/all-MiniLM-L6-v2` | 384-d, 256 word-piece limit |
| Dense embeddings (alt.) | `BAAI/bge-base-en-v1.5` | 768-d, 512 limit, query instruction prefix |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | relevance logits (not probabilities) |
| LLM | Gemini Flash via `google-genai` (`gemini-3.6-flash`, configurable) | text + images; provider interface allows others |

## Datasets
FinQA, TAT-QA, QASPER (run), ChartQA (downloaded, evaluation NOT RUN — needs Gemini) and 21 real-world public PDFs
across 6 domains with 79 evaluation questions (LLM-assisted, anchor-verified, not human-verified).
See [docs/dataset_documentation.md](docs/dataset_documentation.md).

<!-- RESULTS:START -->
## Results (offline retrieval experiments; held-out test splits)

Configuration was chosen on dev splits only (`experiments/results/final_configuration.json`). Full tables: [docs/evaluation_report.md](docs/evaluation_report.md). Nothing below involves the LLM.

| Test set | n | BM25 R@5 | MiniLM R@5 | Hybrid (MiniLM) R@5 | Hybrid + rerank R@5 | Hybrid + rerank MRR |
|---|---|---|---|---|---|---|
| QASPER (research papers) | 236 | 0.485 | 0.530 | 0.553 | 0.669 | 0.504 |
| FinQA (financial facts) | 500 | 0.808 | 0.783 | 0.810 | 0.798 | 0.741 |
| TAT-QA (table + text) | 500 | 0.923 | 0.978 | 0.984 | 0.982 | 0.903 |
| Real-world unseen PDFs (Hit@5) | 23 | 0.957 | 0.739 | 0.870 | 0.913 | 0.775 |

Safe calculator executing gold programs: FinQA dev 97.5% (n=881); FinQA test 98.5% (n=1140); TAT-QA dev 95.7% (n=718); TAT-QA test 97.6% (n=699) — validates the calculator only.

Unanswerable gate (threshold -5.43 chosen on QASPER dev to keep ≥ 90 % of answerable questions): QASPER test keeps 89.1% of answerable and refuses 3/14 unanswerable (AUC 0.65) — a weak signal on research-paper questions; see the report for real-world sets.

**Pending for the full hybrid configuration** — generated-answer accuracy, faithfulness, citation accuracy of generated answers, ChartQA, multimodal ablation, token cost. Commands: `experiments/results/experiment_status.json`.

Findings worth knowing: raw Recall@5 favours big chunks, so chunking was chosen on budget-matched recall (recursive-256 best at equal context); the cross-encoder helped on long documents (QASPER, real PDFs) but not on FinQA's short candidate lists; BM25 is very strong on the real-world set, whose questions share wording with the text.
<!-- RESULTS:END -->

## Verified offline demo on Linux

Use Python 3.12. From the project root run

```bash
bash scripts/install_cpu.sh
source .venv/bin/activate
DOCWISE_RETRIEVAL_MODE=bm25 DOCWISE_RERANK=false DOCWISE_LLM_PROVIDER=mock python -m streamlit run app.py
```

The [independent check](experiments/results/extra_bm25.json) used 15 AI-authored questions across seven new documents. The extractive demo returned the expected phrase and a citation covering the gold page for 8/8 answerable queries. It correctly refused 5/7 unanswerable queries. This small sample uses literal phrase overlap. See the [additional manifest](data/manifests/additional.csv) for 21 URL-only sources and the [new financial benchmark runs](experiments/cloud/) for component metrics.

## Quick start (local hybrid mode)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                      # add GEMINI_API_KEY (optional)
streamlit run app.py
```
Without `GEMINI_API_KEY` the app runs in a clearly labelled **offline extractive mode**: retrieval, citations,
the reranker gate and tables remain available with cached weights. Calculation planning, generated prose and chart interpretation require a live provider.

FastAPI: `uvicorn backend.main:app --port 8000` (docs at `/docs`). Streamlit against the API:
`DOCWISE_API_URL=http://localhost:8000 streamlit run app.py`.

## Google Colab
Upload `DocWise_AI_Final_Verified_Project.zip` to `/content` and open any notebook in `notebooks/`. The first cell unzips
the project and installs requirements. Each code cell has a Hinglish explanation. Open the notebooks in Colab below.

- [00 Master Overview](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/00_Master_Overview.ipynb)
- [01 Data Collection](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/01_Data_Collection.ipynb)
- [02 PDF Processing](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/02_PDF_Processing.ipynb)
- [03 Chunking Experiments](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/03_Chunking_Experiments.ipynb)
- [04 Embedding Experiments](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/04_Embedding_Experiments.ipynb)
- [05 Retrieval Experiments](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/05_Retrieval_Experiments.ipynb)
- [06 Reranking Experiments](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/06_Reranking_Experiments.ipynb)
- [07 Multimodal Graph Table Understanding](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/07_Multimodal_Graph_Table_Understanding.ipynb)
- [08 Numerical Reasoning](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/08_Numerical_Reasoning.ipynb)
- [09 Benchmark Evaluation](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/09_Benchmark_Evaluation.ipynb)
- [10 Unseen PDF Testing](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/10_Unseen_PDF_Testing.ipynb)
- [11 Final Application](https://colab.research.google.com/github/mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG/blob/main/notebooks/11_Final_Application.ipynb)

## Reproducing experiments
```bash
python scripts/download_datasets.py            # FinQA, TAT-QA, QASPER, ChartQA → ~/.docwise/datasets
python scripts/download_documents.py           # 21 real-world PDFs → ~/.docwise/pdfs
python scripts/run_benchmarks.py qasper-chunking --split dev --n-papers 60
python scripts/run_benchmarks.py qasper-retrieval --split dev  --n-papers 80   # also calibrates the gate
python scripts/run_benchmarks.py qasper-retrieval --split test --n-papers 80
python scripts/run_benchmarks.py finqa-retrieval --split test --n 500
python scripts/run_benchmarks.py tatqa-retrieval --split test --n 500
python scripts/run_benchmarks.py calculator
python scripts/run_realworld_eval.py --split dev --chunking-sweep
python scripts/run_realworld_eval.py --split test
python scripts/finalize_results.py
# need GEMINI_API_KEY:
python scripts/run_benchmarks.py chartqa --split test --n 300
python scripts/run_e2e_eval.py --split test --judge
python scripts/run_ablation_study.py multimodal --split test
```

## Testing
```bash
pip install -r requirements-dev.txt
python -m pytest -q                 # unit + integration + 12 end-to-end workflows (LLM mocked)
python -m pytest -q -m live         # live Gemini tests (need GEMINI_API_KEY)
```
Mocked tests verify the pipeline logic; they do **not** prove live Gemini behaviour.
See [docs/test_report.md](docs/test_report.md).

## Project structure
```
app.py                     Streamlit UI          backend/        FastAPI app, routes, schemas
src/docwise/               core package (ingestion, preprocessing, chunking, embeddings, indexing, retrieval,
                           reranking, generation, reasoning, citations, multimodal, storage, pipeline, evaluation)
config/                    settings.yaml, model_config.yaml
scripts/                   downloads, benchmarks, real-world eval, e2e eval, ablations, finalize
notebooks/                 Colab notebooks 00–11 (+ _build generators)
experiments/results|plots  saved metrics (CSV/JSON) and plots
data/                      manifests, redistributable sample PDFs, evaluation questions
tests/                     unit, integration, end_to_end, fixtures (synthetic PDFs, tests only)
docs/                      architecture, methodology, datasets, evaluation report, limitations, interview prep, Codex handoff
ui_mockups/                the three layout options (A chosen)
```

## Privacy and security
- Document text and, for chart questions, page images are sent to the configured LLM provider (Google Gemini) when
  a key is set. Do not upload confidential documents unless that is acceptable.
- Document content is treated as untrusted data (wrapped in source tags; the prompt directs the model to ignore embedded instructions).
- No API keys in code; `.env` is git-ignored. No `eval`/`exec` on model output.
- The API lacks authentication. Gemini attempt budgets are process-local. Keep the API private.

## Limitations
See [docs/limitations.md](docs/limitations.md). Most important: no live-LLM experiment was run in the build
environment, real-world questions are not human-verified, and the gate threshold was calibrated on research papers.

## Deployment

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with Mamta's GitHub account. Choose Create app and deploy from GitHub.
2. Select `mamta-kumari28/DocWise-AI-Multimodal-Document-Analysis-using-RAG`, branch `main`, file `app.py`. Choose Python 3.12 in Advanced settings and request the subdomain `docwise-ai-mamta` if available.
3. Leave Secrets empty for offline generation. For live use, configure a separate `GEMINI_API_KEY` in Streamlit Secrets only after authorization. Do not copy another deployment's credentials. Model weights still need network access at first load.
4. Deploy and check the Reader layout. The repo supplies requirements.txt, packages.txt for English OCR, and .streamlit/config.toml. For constrained environments, use the BM25 setup above.
5. Run **Check Mamta Reader deployment** manually. The workflow targets the public Reader URL above. Use the repository variable `DOCWISE_PUBLIC_URL` only if the app moves. Check the Cloud build commit against main, then test source highlighting, switching documents, export and removal. About Project shows the Git commit when the hosting environment includes the checkout metadata. The workflow records this separately from the grounding revision.

The single-process Streamlit reader highlights unique passages or aligned statement cells on an in-memory page copy.
The optional remote FastAPI client shows the original page image without this highlight overlay.
Image-only scans, ambiguous text, merged cells and complex tables can lack reliable coordinates. The local client serializes PDF processing and chat to protect PyMuPDF state, so concurrent users can experience waiting.
Detailed evidence uses session memory. Clear chat to drop older traces. Avoid uploading sensitive documents.

## Future work
Live Gemini evaluation (answers, faithfulness, ChartQA, multimodal ablation); human verification of the real-world
question set; Indian-domain documents (RBI, NCERT, company annual reports) once accessible; layout-aware table
models for borderless tables; per-domain gate calibration; persistent conversation store and authentication.

## Screenshots

Local Chromium captures with Gemini disabled. Older screenshots and cloud reports elsewhere in this repository document previous revisions.

[Research paper](docs/screenshots/reader/researchReader.png) · [Search scores](docs/screenshots/reader/poolReader.png) · [Execution stages](docs/screenshots/reader/processReader.png) · [Calculation](docs/screenshots/reader/calcReader.png) · [Mobile PDF](docs/screenshots/reader/applemobile.png) · [Mobile chat](docs/screenshots/reader/mobileChat.png)
