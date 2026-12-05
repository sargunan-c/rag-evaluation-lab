# RAG Evaluation Lab

A production-quality engineering evaluation dashboard for Retrieval-Augmented Generation (RAG) pipelines built with **Streamlit**, **Ragas**, **Google Gemini (`google-genai`)**, **FAISS**, and **PyMuPDF**.

Rather than functioning as a generic chat-with-PDF tool, RAG Evaluation Lab systematically decomposes and measures three independent RAG failure modes:

1. **Context Precision** — Retrieval quality: evaluates whether relevant context chunks are ranked above noise relative to the ground-truth answer.
2. **Faithfulness** — Groundedness: decomposes generated answers into atomic claims and verifies the fraction supported by retrieved contexts (detecting hallucinations).
3. **Answer Relevancy** — Response alignment: measures how directly and completely the generated answer addresses the original question without drift or evasion.

---

## Architecture & Project Structure

```text
rag-evaluation-lab/
├── streamlit_app.py               # Multi-page Streamlit entrypoint (top navigation + shared sidebar)
├── app_pages/
│   ├── overview.py                # Metric definitions, workflow diagram, readiness & sample kit loader
│   ├── documents.py               # In-memory PDF/TXT upload, overlap chunking, FAISS indexing & retrieval probe
│   ├── dataset.py                 # CSV/JSON upload, template download, interactive Q&A editor & validation
│   ├── run_evaluation.py          # End-to-end execution: FAISS -> Gemini RAG -> Ragas scoring
│   └── results.py                 # KPIs, ECharts comparison, weak/failed flags, drill-down & CSV export
├── src/rag_eval_lab/
│   ├── config.py                  # Defaults, bounds, model options, and secret resolution priority
│   ├── exceptions.py              # Typed domain exceptions with actionable retry/fix guidance
│   ├── utils.py                   # Error sanitization, 429/timeout classification, exponential backoff, CSV helper
│   ├── document_processor.py      # Safe PyMuPDF/TXT extraction, boundary-aware overlapping chunker
│   ├── dataset.py                 # Dataset schema parsing, alias mapping, strict validation & sample kit
│   ├── embeddings.py              # Official google-genai batch embeddings client
│   ├── vector_store.py            # Normalized cosine-similarity FAISS IndexFlatIP retriever
│   ├── rag_pipeline.py            # Grounded Gemini generation over retrieved chunks
│   ├── evaluator.py               # Ragas v2 evaluation runner with explicit NaN/partial failure handling
│   └── ui/
│       ├── state.py               # Session state initialization & index signature tracking
│       └── sidebar.py             # Shared model, chunking, retrieval, and secret controls
├── tests/                         # Automated pytest + AppTest suite (mocked Gemini & Ragas calls)
├── .streamlit/config.toml         # Dual light/dark developer theme and upload size configuration
├── .env.example                   # Environment variable template (safe to commit)
├── .gitignore                     # Excludes .env, .streamlit/secrets.toml, .venv, caches
├── pyproject.toml                 # Project metadata and pytest configuration
├── requirements.txt               # Pinned runtime dependencies for local & Streamlit Cloud
└── requirements-dev.txt           # Development/test dependencies (pytest)
```

---

## Core Design Principles

- **Zero Fabricated Scores**: If a Ragas metric or RAG step fails or returns `NaN`, the value stays `N/A` (`NaN` in DataFrame/CSV) and is flagged explicitly with sanitized diagnostics.
- **Resilient Error Handling**: Classifies missing/invalid keys, unsupported or empty/scanned/encrypted files, HTTP 429 quota limits, and network timeouts with exponential backoff and clear retry guidance.
- **Secret Hygiene**: Never persists uploaded documents to disk, never logs raw API keys, and redacts credential patterns (`AIza...`, `Bearer ...`) from surfaced error messages.

---

## Local Setup & Running

### Prerequisites

- Python **3.10 – 3.12** (tested on Python **3.12**)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Create a virtual environment and install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and set your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

> You can also enter a key directly in the sidebar for a single browser session without saving it to `.env`.

### 3. Launch the Streamlit application

```bash
streamlit run streamlit_app.py
```

The app opens at `http://localhost:8501`.

---

## Usage Walkthrough

1. **Overview**: Review the three Ragas metrics and current readiness checklist. Optionally click **Load sample runbook and 4 Q&A pairs** to populate realistic test inputs immediately.
2. **Document Upload**: Upload `.pdf` or `.txt` files (processed strictly in memory). Tune `chunk_size` and `chunk_overlap` in the sidebar, inspect generated chunks, click **Build FAISS vector index**, and optionally verify retrieval ranking using the Retrieval Sandbox Check.
3. **Evaluation Dataset**: Upload a `.csv` or `.json` dataset (with `question` and `ground_truth` columns/keys), download the CSV template, or edit rows directly in the interactive grid. Click **Save & validate dataset**.
4. **Run Evaluation**: Review the pre-flight readiness checklist and click **Run full RAG + Ragas evaluation**. The runner builds or reuses the FAISS index, generates grounded Gemini answers, and scores all three Ragas metrics per question.
5. **Results Dashboard**: Inspect aggregate KPIs, per-question metric comparison charts, weak/failed metric flags, retrieved chunk contexts vs. ground truth vs. generated answers, and download the complete report as CSV.

### Expected Dataset Formats

**CSV:**
```csv
question,ground_truth
What is the monthly availability SLO?,The Checkout API maintains a 99.95% monthly availability SLO.
```

**JSON:**
```json
[
  {
    "question": "What is the monthly availability SLO?",
    "ground_truth": "The Checkout API maintains a 99.95% monthly availability SLO."
  }
]
```

---

## Running Automated Tests

All unit, integration, and Streamlit UI (`AppTest`) tests mock external Gemini/Ragas network calls so the test suite runs offline without consuming API quota:

```bash
pytest
```

Run verbose output:
```bash
pytest -v
```

---

## Deploying for Free on Streamlit Community Cloud

The repository is configured for zero-cost deployment on **Streamlit Community Cloud**.

### Pre-Deployment Checklist

- Confirm `.env` and `.streamlit/secrets.toml` are **not** committed to Git (`git status` should never list them; both are ignored in `.gitignore`).
- Confirm `requirements.txt`, `streamlit_app.py`, `app_pages/`, `src/`, and `.streamlit/config.toml` are pushed to your GitHub repository.

### Step-by-Step Deployment

1. Push this project to a public or private GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** (or **New app**) -> **Deploy a public app from GitHub** (or select your repo).
4. Fill in the deployment fields:
   - **Repository**: `<your-username>/<your-repo>`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`
5. Click **Advanced settings...**:
   - **Python version**: Select **3.12** (matches pinned wheels in `requirements.txt`).
   - **Secrets**: Add your Gemini API key in TOML format:
     ```toml
     GEMINI_API_KEY = "your_gemini_api_key_here"
     ```
     *(Alternatively, omit the global secret if each user should supply their own key via the sidebar session input.)*
6. Click **Deploy!** and monitor the build logs until the app reaches the running state.

### Secret Resolution Precedence

The application checks credentials in this order:
1. Session input entered in the sidebar (stored in memory for that browser session only)
2. Streamlit Secrets (`st.secrets["GEMINI_API_KEY"]` or `st.secrets["GOOGLE_API_KEY"]`)
3. Environment variables / `.env` (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)
