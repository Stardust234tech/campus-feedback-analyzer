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
│   ├── llm_engine.py           # Module 1: Local Qwen Inference (Ollama)
│   ├── embedding_engine.py     # Module 2: Multilingual Sentence Transformers
│   ├── db_manager.py           # Module 3: SQLite/MySQL & ChromaDB setup
│   └── evaluation.py           # Module 4: F1 and Cross-Language Bias metrics
├── data/
│   └── human_labelled_test.csv # Ground truth dataset for evaluation
└── tests/
    ├── __init__.py
    ├── test_llm_engine.py      # Tests for Module 1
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

## Module 1: Local LLM Engine (`src/llm_engine.py`)

`analyze_feedback(feedback_text)` ingests English, Hindi, or Tamil feedback text and returns a schema-validated English classification dictionary using local Ollama inference (`OLLAMA_MODEL` / `OLLAMA_HOST` from `.env`):
- `sentiment`: `"Positive"`, `"Negative"`, or `"Neutral"`
- `aspect`: `"Academics"`, `"Hostel"`, `"Food"`, `"Infrastructure"`, or `"Admin"`
- `urgency`: `"Low"`, `"Medium"`, or `"High"`
- `theme`: A 3–5 word actionable summary in English

## Module 2: Multilingual Embeddings (`src/embedding_engine.py`)

`get_embedding(text)` and `get_embeddings(texts)` lazily load `EMBEDDING_MODEL` from `.env` (defaulting to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) and return L2-normalized 384-dimensional `list[float]` vectors across English, Hindi, and Tamil for semantic search.

## Module 3: Database Manager (`src/db_manager.py`)

Persists structured feedback records in SQLite (`SQLITE_DB_PATH`) and semantic vectors in ChromaDB (`CHROMA_DB_PATH`):
- `init_relational_db()` initializes and returns the SQLite connection (auto-migrating `theme` if needed).
- `store_feedback(text, language, ai_json, embedding)` atomically inserts into SQLite and ChromaDB (rolling back SQLite if vector indexing fails).
- `get_all_feedback()`, `search_similar_feedback()`, and `mark_feedback_verified()` support dashboard analytics, semantic search, and human verification.

## Module 4: Evaluation & Bias Metrics (`src/evaluation.py`)

Evaluates model quality and cross-language fairness against `data/human_labelled_test.csv` (15 balanced English, Hindi, and Tamil ground-truth samples):
- `calculate_metrics(true_labels, predicted_labels, languages)` computes global macro F1, accuracy, per-language F1 breakdown, and `max_language_gap` (language bias disparity).
- `evaluate_predictions()` and `evaluate_csv()` compute sentiment, aspect, and urgency reports across the labelled test dataset.

## Module 5: Streamlit Frontend & Dashboard (`app.py`)

Ties Modules 1–4 together with a Student Input form and Admin Dashboard (KPIs, aspect/sentiment/language/urgency bar charts, human-in-the-loop label verification, cross-language semantic search, and F1/bias auditing):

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
