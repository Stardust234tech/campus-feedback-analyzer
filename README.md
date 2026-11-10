# Low-Cost Multilingual Campus Feedback Analyzer

A privacy-first, locally-hosted AI pipeline designed to analyze student feedback in **English**, **Hindi**, and **Tamil** without relying on paid cloud APIs. See [project_blueprint.md](project_blueprint.md) for the full architecture and module specifications.

## Project Structure

```text
.
├── project_blueprint.md        # Architecture & module implementation guide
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
    └── test_llm_engine.py      # Tests for Module 1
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

### Running Tests

- **Unit tests (mocked Ollama)**:
  ```powershell
  pytest -m "not integration" -v
  ```
- **All tests including live Ollama multilingual tests** (requires Ollama running with `qwen2.5:1.5b`):
  ```powershell
  $env:RUN_OLLAMA_INTEGRATION="1"; pytest -v
  ```
