# Low-Cost Multilingual Campus Feedback Analyzer

A privacy-first, locally-hosted AI pipeline designed to analyze student feedback in **English**, **Hindi**, and **Tamil** without relying on paid cloud APIs. See [project_blueprint.md](project_blueprint.md) for the full architecture and module specifications.

## Project Structure

```text
.
├── project_blueprint.md        # Architecture & module implementation guide
├── pytest.ini                  # Pytest configuration & integration markers
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .env                        # Local environment variables (gitignored)
├── app.py                      # Module 5: Streamlit Frontend & Dashboard
├── src/
│   ├── __init__.py
│   ├── llm_engine.py           # Module 1: Local Qwen Inference & Multi-Mode Dispatcher
│   ├── jev_engine.py           # JEV System One / OpenCode Zen decision engine
│   ├── embedding_engine.py     # Module 2: Multilingual Sentence Transformers
│   ├── db_manager.py           # Module 3: SQLite/MySQL & FAISS/ChromaDB setup
│   └── evaluation.py           # Module 4: F1 and Cross-Language Bias metrics
├── data/
│   └── human_labelled_test.csv # Ground truth dataset for evaluation
└── tests/
    ├── __init__.py
    ├── test_llm_engine.py      # Tests for Module 1
    ├── test_jev_engine.py      # Tests for JEV Engine & Multi-mode
    ├── test_embedding_engine.py # Tests for Module 2
    ├── test_db_manager.py      # Tests for Module 3
    ├── test_evaluation.py      # Tests for Module 4
    └── test_app.py             # Tests for Module 5
```

## Setup

1. **Activate the Python virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies** (already installed if `.venv` was set up):
   ```powershell
   pip install -r requirements.txt
   ```

3. **Start Ollama & pull the local model for Module 1**:
   ```powershell
   ollama pull qwen2.5:1.5b
   ollama run qwen2.5:1.5b
   ```

## Dual Analysis Modes: LLM Mode & JEV Mode

The system features two selectable analysis engines, toggleable via buttons in both the sidebar and student input interface:

1. **🤖 LLM Mode (Local CPU Ollama)**:
   - Uses local `qwen2.5:1.5b` served via Ollama (`http://localhost:11434`).
   - 100% offline, privacy-first, zero cost, no external cloud dependencies.
   - Generates structured schema-validated JSON with sentiment, aspect, urgency, and actionable English theme.

2. **⚡ JEV Mode (OpenCode Zen System One)**:
   - Uses the TypeSafe AI / OpenCode Zen System One decision API (`https://opencode.ai/zen/v1/systemone` or `https://api.typesafe.ai/v1/systemone` with model `jev-1.13-free`).
   - Fast, typed decision modeling for high-throughput feedback classification.
   - Configurable in `.env` or interactively in the Streamlit sidebar (API key and endpoint preset).
   - Generates typed criteria choices and automated campus action themes.

### Activating Modes via Buttons
- **Sidebar & Form Mode Buttons**: Switch active engine at any time with `🤖 LLM Mode` and `⚡ JEV Mode`.
- **Direct Submission Buttons**: Click `🤖 Submit (LLM Mode)` or `⚡ Submit (JEV Mode)` to route the current feedback directly through your chosen engine.
- Stored records in SQLite and FAISS track which engine analyzed each submission (`engine: "llm"` vs `engine: "jev"`).

## Module 1: Local LLM Engine (`src/llm_engine.py`)

`analyze_feedback(feedback_text)` ingests English, Hindi, or Tamil feedback text and returns a schema-validated English classification dictionary using local Ollama inference (`OLLAMA_MODEL` / `OLLAMA_HOST` from `.env`):
- `sentiment`: `"Positive"`, `"Negative"`, or `"Neutral"`
- `aspect`: `"Academics"`, `"Hostel"`, `"Food"`, `"Infrastructure"`, or `"Admin"`
- `urgency`: `"Low"`, `"Medium"`, or `"High"`
- `theme`: A 3–5 word actionable summary in English

## Module 2: Multilingual Embeddings (`src/embedding_engine.py`)

`get_embedding(text)` and `get_embeddings(texts)` lazily load `EMBEDDING_MODEL` from `.env` (defaulting to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) and return L2-normalized 384-dimensional `list[float]` vectors across English, Hindi, and Tamil for semantic search.

## Module 3: Database Manager (`src/db_manager.py`)

Persists structured feedback records in SQLite (`SQLITE_DB_PATH`) and dense vector embeddings in FAISS (`FAISS_INDEX_PATH`) and ChromaDB (`CHROMA_DB_PATH`):
- `init_relational_db()` initializes the SQLite schema (auto-migrating `theme` and `embedding` BLOB columns).
- `store_feedback(text, language, ai_json, embedding)` atomically inserts records into SQLite, indexes vectors into FAISS with SQLite ID mapping, and updates ChromaDB.
- `search_feedback_faiss(query_embedding, n_results=5, aspect=None)` performs lightning-fast vector similarity search across all languages with optional aspect filtering (`Food`, `Infrastructure`, `Hostel`, `Academics`, `Admin`).
- `get_all_feedback()`, `search_similar_feedback()`, and `mark_feedback_verified()` support dashboard analytics, semantic search, and human verification.

## Module 4: Evaluation & Bias Metrics (`src/evaluation.py`)

Evaluates model quality and cross-language fairness against `data/human_labelled_test.csv` (25 balanced samples across English, Hindi, Tamil, Hinglish, and Tanglish) and live human-verified entries from SQLite:
- `calculate_metrics(true_labels, predicted_labels, languages)` computes global macro F1, accuracy, per-class F1 breakdown, per-language F1 breakdown, and `max_language_gap` (language bias disparity).
- `evaluate_engine(dataset, engine="llm"|"jev", use_cache=True)` benchmarks either engine with latency tracking and automatic disk caching (`data/jev_eval_cache.json`) to protect free-tier JEV credits.
- `compare_engines_evaluation(dataset)` executes side-by-side benchmarking comparing LLM vs JEV Macro F1, accuracy, and latency deltas.
- `get_combined_evaluation_dataset(include_verified_db=True)` seamlessly merges base ground truth with records verified by administrators in the dashboard.

## Module 5: Streamlit Frontend & Dashboard (`app.py`)

Ties Modules 1–4 together with a Student Input form and Admin Dashboard (KPIs, aspect/sentiment/language/urgency bar charts, human-in-the-loop label verification, FAISS-powered cross-language semantic search with aspect filtering, and F1/bias auditing):

```powershell
ollama serve
```
In a second terminal (with `.venv` activated):
```powershell
streamlit run app.py
```

### Running Tests

- **Unit tests only (fast, mocked models)**:
  ```powershell
  pytest -m "not integration" -v
  ```
- **Live integration tests** (requires Ollama with `qwen2.5:1.5b` and/or downloading the Hugging Face embedding model):
  ```powershell
  $env:RUN_OLLAMA_INTEGRATION="1"; $env:RUN_EMBEDDING_INTEGRATION="1"; pytest -v
  ```
