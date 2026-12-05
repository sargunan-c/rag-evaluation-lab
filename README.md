# RAG Evaluation Lab

A transparent RAG evaluation workbench that scores retrieval quality, groundedness, and response relevance across uploaded documents without fabricating missing API scores.

**[Live Demo](https://rag-evaluation-lab-kplscavhcvhqddcodgfmbp.streamlit.app/)**

[![GitHub Repo](https://img.shields.io/badge/GitHub-sargunan--c%2Frag--evaluation--lab-181717?logo=github)](https://github.com/sargunan-c/rag-evaluation-lab)

Built with Python, Ragas, Gemini API, Streamlit.

Evaluates RAG pipelines across three independent metrics: **Context Precision**, **Faithfulness**, and **Answer Relevancy**.

> **Troubleshooting:** First load may take 30–60 seconds if the app is waking from sleep.

---

## Sample Run (real output)

Sample run: 10/12 metrics scored; 2 marked Partial due to upstream 503 after retries.

| Question | Context Precision | Faithfulness | Answer Relevancy | Status |
|---|---|---|---|---|
| Q1: What is the monthly availability SLO and p95 latency target for the ACME Checkout API? | `N/A` *(HTTP 503 after 4 attempts)* | Scored *(Pass)* | Scored *(Pass)* | `Partial` |
| Q2: Within how many minutes must a SEV-1 incident be acknowledged, and what happens if it is missed? | Scored *(Pass)* | Scored *(Pass)* | Scored *(Pass)* | `Pass` |
| Q3: How often are embedding indexes refreshed and how are stale Redis cache entries invalidated? | `1.0` | Scored *(Pass)* | Scored *(Pass)* | `Pass` |
| Q4: What canary rollout traffic percentages are used for production deployments? | `N/A` *(HTTP 503 after 4 attempts)* | Scored *(Pass)* | Scored *(Pass)* | `Partial` |

`Partial` / `N/A` means a metric could not be scored because the judge API failed after retries — deliberately preserved as `N/A` instead of a misleading `0`.

*Note: Exact decimal scores for Faithfulness, Answer Relevancy, and Q2 Context Precision were not persisted in repository logs from that run, so scored cells without saved decimals are labeled `Scored (Pass)` rather than approximated.*

---

## Architecture & Project Structure

```text
PDF / TXT Upload ──▶ Safe In-Memory Extraction ──▶ Boundary-Aware Overlap Chunking
                                                            │
                                                            ▼
Questions + Ground Truth ──▶ Top-K FAISS Retrieval ◀── Gemini Embeddings + IndexFlatIP
                                    │
                                    ▼
                     Grounded Gemini RAG Generation (`gemini-3.5-flash-lite`)
                                    │
                                    ▼
        Ragas Async Evaluation (Bounded Concurrency + Retry/Backoff)
                                    │
                                    ▼
              KPIs, Weak/Failed Diagnostics & Sanitized CSV Export
```

```text
rag-evaluation-lab/
├── streamlit_app.py                  # Multi-page entrypoint (`src/` on sys.path, top nav, shared sidebar)
├── app_pages/
│   ├── overview.py                   # Metric explanations, Mermaid workflow, readiness & sample kit loader
│   ├── documents.py                  # In-memory PDF/TXT upload, chunk inspection, FAISS build & probe
│   ├── dataset.py                    # CSV/JSON upload, template download, interactive Q&A editor & validation
│   ├── run_evaluation.py             # Stage 1-3 execution with progress tracking, status recovery & summary
│   └── results.py                    # Aggregate KPIs, ECharts comparison, weak/failed diagnosis & CSV export
├── src/rag_eval_lab/
│   ├── __init__.py                   # Package version metadata
│   ├── config.py                     # Model options, chunk/retrieval/retry defaults & secret precedence
│   ├── exceptions.py                 # Typed exceptions with user-facing recovery guidance
│   ├── utils.py                      # Error sanitization, 429/500/503/504/timeout classification & backoff
│   ├── document_processor.py         # PyMuPDF/TXT extraction and section/sentence/word-aware chunker
│   ├── dataset.py                    # Dataset parsing, column alias resolution, validation & sample kit
│   ├── embeddings.py                 # Batch `google-genai` embeddings client with timeout & backoff
│   ├── vector_store.py               # L2-normalized FAISS `IndexFlatIP` retriever with relevance pruning
│   ├── rag_pipeline.py               # Context-grounded Gemini answer generation across validated samples
│   ├── evaluator.py                  # Ragas async scorer, semaphore concurrency, retry exhaustion & NaN metrics
│   └── ui/
│       ├── state.py                  # Session state initialization & corpus/index signature tracking
│       └── sidebar.py                # Shared API key, model, chunking, Top-K & threshold controls
├── tests/                            # 56 mocked pytest & Streamlit AppTest tests across 7 test modules
├── .streamlit/config.toml            # Dual light/dark theme, typography & 20 MB upload cap
├── .env.example                      # Environment variable template (safe to commit)
├── .gitignore                        # Excludes .env*, .streamlit/secrets.toml, .venv, caches, logs
├── pyproject.toml                    # Package metadata (`requires-python >= 3.10`) and pytest config
├── requirements.txt                  # Pinned runtime dependencies
└── requirements-dev.txt              # Development/test dependencies (`-r requirements.txt`, pytest)
```

---

## Evaluation Metrics

RAG Evaluation Lab measures three complementary quality dimensions against a default weak-metric flag threshold of `0.65` (configurable from `0.30` to `0.90` in the sidebar):

| Metric | Failure Mode Measured | Required Inputs | Interpretation & Engineering Signal |
|---|---|---|---|
| **Context Precision** | Retrieval ranking quality | `question`, `ground_truth`, `retrieved_contexts` | Measures whether relevant chunks are ranked above irrelevant noise. Low scores suggest tuning `chunk_size`, `chunk_overlap`, `top_k`, or retrieval similarity pruning. |
| **Faithfulness** | Groundedness & hallucination | `question`, `generated_answer`, `retrieved_contexts` | Decomposes the generated answer into atomic claims and checks what fraction is directly supported by retrieved chunks. Low scores indicate unsupported claims or prompt drift. |
| **Answer Relevancy** | Question-to-answer alignment | `question`, `generated_answer` + embeddings | Evaluates how directly and completely the response answers the prompt without evasion or off-topic filler. Low scores point to incomplete or tangential answers. |

Metrics that fail after retry exhaustion remain `N/A` (`NaN` in DataFrames), compute per-question `mean_score` strictly across available finite scores, and mark rows as **`Partial`** (never `"Pass"`) with explicit error diagnostics explaining that upstream API errors are not RAG quality failures.

---

## Key Capabilities & Engineering Design

- **Controlled In-Memory Pipeline**: Validates and extracts `.pdf` and `.txt` files in memory (`<= 10 MB` default per file), splits text along section headings, paragraph breaks, sentence boundaries, and word boundaries without broken fragments, and indexes chunks into a cosine-similarity **FAISS** (`IndexFlatIP`) vector store.
- **Relevance-Pruned Retrieval**: Filters weak lower-ranked chunks using configurable cosine-similarity floor (`min_similarity = 0.15`) and top-match ratio (`min_score_ratio = 0.50`) thresholds while retaining the strongest positive match under default settings.
- **Independent Ragas Scoring**: Evaluates each question across **Context Precision**, **Faithfulness**, and **Answer Relevancy** using `gemini-3.5-flash-lite` (default) and `gemini-embedding-001`.
- **Zero Fabricated Scores & Resilient Execution**: Bounds judge concurrency (`2` concurrent judge calls), enforces `60s` request timeouts, retries transient `429`/`500`/`503`/`504` and timeout errors with exponential backoff, jitter, and `Retry-After` awareness (`max_retries = 3`, up to `4` attempts), and preserves unscoreable metrics explicitly as `N/A` / `NaN` rather than substituting `0`.
- **Actionable Diagnostics & CSV Export**: Distinguishes genuine low RAG quality scores (`< 0.65`) from upstream Gemini API availability failures, separates `Pass`, `Weak`, `Partial`, and `Failed` rows, supports per-question chunk inspection, and exports sanitized CSV reports.

---

## Technology Stack

| Layer | Technology / Package | Purpose |
|---|---|---|
| Frontend & Charts | `streamlit==1.68.0` | Multi-page app (`st.navigation`), ECharts comparisons, Mermaid pipeline diagram, themed UI |
| Evaluation Metrics | `ragas==0.4.4`, `instructor==1.18.0`, `datasets==5.2.0` | Async Ragas evaluation for Context Precision, Faithfulness, and Answer Relevancy |
| LLM & Embeddings | `google-genai==3.7.0` | Default LLM `gemini-3.5-flash-lite` (also `gemini-2.5-pro`, `gemini-2.0-flash`); default embeddings `gemini-embedding-001` (also `text-embedding-004`) |
| Vector Retrieval | `faiss-cpu==1.16.0`, `numpy==2.5.5` | L2-normalized `IndexFlatIP` cosine similarity search with threshold pruning |
| Document & Data Processing | `pymupdf==2.2`, `pandas==3.1.2`, `pydantic==2.14.4`, `jsonref==1.1.0` | In-memory PDF text extraction, dataset validation, DataFrame diagnostics, CSV export |
| Configuration & Testing | `python-dotenv==1.2.4`, `pytest==9.2.0` | `.env` configuration loading; mocked offline unit, integration, and `AppTest` UI tests |

---

## Local Setup & Usage

### Prerequisites

- **Python 3.10+** (verified on **Python 3.12**)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Clone and install dependencies

```bash
git clone https://github.com/sargunan-c/rag-evaluation-lab.git
cd rag-evaluation-lab
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

> For runtime-only installation without `pytest`, install `pip install -r requirements.txt`.

### 2. Configure environment variables

Copy `.env.example` to `.env` (`.gitignore` excludes `.env` and `.streamlit/secrets.toml` from version control):

```bash
cp .env.example .env
```

Set your Gemini API key and optional defaults in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
# GOOGLE_API_KEY=your_gemini_api_key_here

GEMINI_LLM_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
DEFAULT_CHUNK_SIZE=800
DEFAULT_CHUNK_OVERLAP=150
DEFAULT_TOP_K=4
MAX_UPLOAD_MB=10
```

**Credential resolution order:**
1. Session override entered in the sidebar (`type="password"`, stored in memory for that browser session only)
2. Streamlit Secrets (`st.secrets["GEMINI_API_KEY"]` or `st.secrets["GOOGLE_API_KEY"]`)
3. Environment variables / `.env` (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)

### 3. Launch the app

```bash
streamlit run streamlit_app.py
```

The application opens at `http://localhost:8501`.

### 4. End-to-End Walkthrough

1. **Overview**: Review metric definitions and pipeline readiness, or click **Load sample runbook and 4 Q&A pairs** to load the built-in ACME reliability runbook (`acme_reliability_runbook.txt`) and 4 Q&A pairs (`Q1`–`Q4`).
2. **Document Upload**: Upload `.pdf` or `.txt` files (in memory only), adjust `Chunk size` (`100`–`4000`, default `800`) and `Chunk overlap` (`0`+, default `150`) in the sidebar, click **Process uploaded documents**, build the FAISS index, and optionally run the **Retrieval sandbox check**.
3. **Evaluation Dataset**: Upload a `.csv` or `.json` dataset (up to `100` rows per run), download the CSV template, or edit rows inline, then click **Save & validate dataset**.
4. **Run Evaluation**: Verify readiness and click **Run full RAG + Ragas evaluation** to execute indexing (if needed), grounded Gemini generation, and Ragas metric scoring.
5. **Results Dashboard**: Inspect aggregate scores, `Passing questions`, `Weak & failed metric diagnosis`, status-filtered per-question rows, retrieved contexts, sanitized errors, and download the CSV report.

### Supported Dataset Formats

Datasets require non-empty `question` and `ground_truth` fields without duplicate questions (case-insensitive aliases supported: `question` / `user_input` / `query` / `prompt` and `ground_truth` / `reference` / `expected_answer` / `ground_truths`).

**CSV (`utf-8`):**
```csv
question,ground_truth
What is the monthly availability SLO?,The ACME Checkout API maintains a 99.95% monthly availability SLO.
```

**JSON (`utf-8`, array or `{"samples": [...]}`):**
```json
[
  {
    "question": "What is the monthly availability SLO?",
    "ground_truth": "The ACME Checkout API maintains a 99.95% monthly availability SLO."
  }
]
```

---

## Validation

### Automated Test Suite (Offline / Mocked)

Run the test suite locally:

```bash
pytest
```

For verbose output:

```bash
pytest -v
```

- **Latest full run result**: **56 passed**, with **1 upstream deprecation warning** (`ragas/llms/base.py` importing `langchain_community.chat_models.vertexai.ChatVertexAI`).
- **Scope caveat**: All 56 unit, integration, and Streamlit `AppTest` tests **mock external Gemini and Ragas network calls**. They verify text extraction, chunk boundaries, dataset validation, FAISS cosine similarity and pruning, retry/backoff/exhaustion behavior, partial `N/A` preservation, UI rendering, and CSV export, but **do not exercise or prove live Gemini API availability**.

### Latest Live Sample Evaluation (`acme_reliability_runbook.txt`)

- **Run scope**: 4 evaluation questions (`Q1`–`Q4`) × 3 metrics (`12` total metric evaluations).
- **Available scores**: **10 of 12** metric scores computed cleanly.
- **Per-question outcome**:
  - **Q2** and **Q3** passed all three metrics (`Context Precision`, `Faithfulness`, `Answer Relevancy`).
  - **Q1** and **Q4** completed as **`Partial`**: `Faithfulness` and `Answer Relevancy` succeeded, while `Context Precision` remained **`N/A`** after **Gemini HTTP 503** persisted across all **4 attempts** (`max_retries = 3`).
- Unavailable metrics are preserved as `N/A` (never coerced to `0`), excluded from `mean_score` calculations, and reported explicitly in warnings and CSV error diagnostics.

---

## Deployment on Streamlit Community Cloud

1. Push the repository (`https://github.com/sargunan-c/rag-evaluation-lab`) to GitHub and verify `.env` and `.streamlit/secrets.toml` are untracked (`git status`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and create a new app from the repository (`main` branch, main file path: `streamlit_app.py`).
3. Open **Advanced settings**:
   - **Python version**: **3.12** (matches pinned dependencies in `requirements.txt`)
   - **Secrets** *(optional if users supply their own key in the sidebar)*:
     ```toml
     GEMINI_API_KEY = "your_gemini_api_key_here"
     ```
4. Deploy and monitor the build logs until running.

> **Hosting vs. API Billing:** Streamlit Community Cloud offers a free hosting tier for eligible public/community apps, **but Google Gemini API usage (`gemini-embedding-001`, `gemini-3.5-flash-lite`, etc.) is not free infrastructure from Streamlit**—every embedding, generation, and Ragas judge request uses your API key and is subject to Google's applicable Gemini API quotas, rate limits, and pricing.

---

## Live Demo & Screenshots

- **Live Demo**: [https://rag-evaluation-lab-kplscavhcvhqddcodgfmbp.streamlit.app/](https://rag-evaluation-lab-kplscavhcvhqddcodgfmbp.streamlit.app/)
- **Troubleshooting**: First load may take 30–60 seconds if the app is waking from sleep.

### Overview
![Overview Page](docs/screenshots/overview.png)
*Overview page showing metric definitions, workflow diagram, **Load sample runbook and 4 Q&A pairs** trigger, and pipeline-ready state.*

### Document Upload & Retrieval Probe
![Document Upload and Retrieval Probe](docs/screenshots/upload_probe.png)
*Document Upload view displaying chunk previews, built FAISS index metadata, and cosine-similarity retrieval probe results.*

### Results Dashboard
![Results Dashboard](docs/screenshots/results.png)
*Results Dashboard showing aggregate metric cards, ECharts comparison, and explicit Partial/N/A diagnostics after HTTP 503 retry exhaustion.*

---

## Limitations & Operational Notes

- **External API dependency & quota sensitivity**: Live indexing, answer generation, and Ragas evaluation depend on Gemini API availability and account RPM/TPM quotas. Persistent upstream errors (such as HTTP `503` or `429`) after `4` attempts leave affected metrics as `N/A` rather than falling back silently to another model or inventing scores.
- **Valid API key required**: Live runs require a valid `GEMINI_API_KEY` supplied via `.env`, Streamlit Secrets, or the sidebar session field.
- **Session-only memory**: Uploaded documents, chunks, FAISS vectors, and evaluation results reside strictly in Streamlit session memory (`RAM`) and are cleared on browser reload or server restart.
- **Text-based PDFs only**: PyMuPDF extracts embedded text layers; image-only/scanned PDFs without OCR text are intentionally rejected with actionable guidance.
- **Judge latency**: Evaluating each question executes 3 Ragas LLM-as-a-judge calls throttled to `2` concurrent judge requests by default (`60s` per-attempt timeout), so large datasets take proportionally longer under rate limits.
