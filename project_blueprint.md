# Low-Cost Multilingual Campus Feedback Analyzer
**Project Blueprint & Implementation Guide**

## 1. Project Overview
A privacy-first, locally-hosted AI pipeline designed to analyze student feedback in English, Hindi, and Tamil. It extracts sentiment, specific aspects (e.g., Hostel, Academics), urgency, and actionable themes without relying on paid cloud APIs. It also actively monitors for cross-language bias and classification quality.

### Core Objectives
* **Privacy:** 100% local inference (no data sent to OpenAI/Google).
* **Multilingual:** Native processing of English, Hindi, and Tamil without translation layers.
* **Low-Cost:** Optimized to run on standard CPU hardware.
* **Accountability:** Built-in tracking for Aspect/Sentiment F1 scores and language bias.

### Tech Stack
* **UI/Dashboard:** Streamlit
* **Local LLM (Inference):** Ollama + `qwen2.5:1.5b` (Generates JSON classification)
* **Embedding Model:** Hugging Face `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Semantic search)
* **Relational DB:** MySQL (or SQLite for MVP)
* **Vector DB:** ChromaDB (for semantic similarity)
* **Metrics:** Scikit-Learn (F1 scores, bias tracking)

---

## 2. Directory Structure
Create a root folder named `campus_feedback_analyzer` and set up the following files:

```text
campus_feedback_analyzer/
│
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (DB credentials)
│
├── src/                        # Main source code folder
│   ├── __init__.py
│   ├── llm_engine.py           # Module 1: Qwen Inference
│   ├── embedding_engine.py     # Module 2: Sentence Transformers
│   ├── db_manager.py           # Module 3: MySQL & Chroma setup
│   └── evaluation.py           # Module 4: F1 and Bias calculation
│
├── app.py                      # Module 5: Streamlit Frontend & Dashboard
│
└── data/
    └── human_labelled_test.csv # Ground truth dataset for evaluation
```

---

## 3. Module-by-Module Implementation Guide

### Module 1: The Local LLM Engine (`src/llm_engine.py`)
**Goal:** Ingest multilingual text and output structured English JSON.
**Setup:** Install Ollama and run `ollama run qwen2.5:1.5b` in your terminal.

```python
import ollama
import json

def analyze_feedback(feedback_text):
    system_prompt = """
    Analyze the student feedback and categorize it into the following strictly:
    - sentiment: "Positive", "Negative", or "Neutral"
    - aspect: "Academics", "Hostel", "Food", "Infrastructure", or "Admin"
    - urgency: "Low", "Medium", or "High"
    - theme: A 3-5 word actionable summary.
    Output ONLY a valid JSON object.
    """
    try:
        response = ollama.chat(
            model='qwen2.5:1.5b',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': feedback_text}
            ],
            format='json',
            options={'temperature': 0.1}
        )
        return json.loads(response['message']['content'])
    except Exception as e:
        return {"error": str(e)}
```

### Module 2: Multilingual Embeddings (`src/embedding_engine.py`)
**Goal:** Convert Hindi, Tamil, and English text into mathematically comparable vectors for search.

```python
from sentence_transformers import SentenceTransformer

# Loads the lightweight multilingual model
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

def get_embedding(text):
    """Returns a 384-dimensional vector list for the given text."""
    embedding = model.encode(text)
    return embedding.tolist()
```

### Module 3: Database Manager (`src/db_manager.py`)
**Goal:** Save structured data to a relational DB and vectors to Chroma. *(Note: Using SQLite here for easy MVP setup, but easily swappable to MySQL).*

```python
import sqlite3
import chromadb
from datetime import datetime

# 1. Relational DB (Structured Data)
def init_relational_db():
    conn = sqlite3.connect('campus_feedback.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY,
                    timestamp DATETIME,
                    raw_text TEXT,
                    language TEXT,
                    sentiment TEXT,
                    aspect TEXT,
                    urgency TEXT,
                    human_verified BOOLEAN DEFAULT 0
                )''')
    conn.commit()
    return conn

# 2. Vector DB (Semantic Search)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="feedback_vectors")

def store_feedback(text, language, ai_json, embedding):
    # Store in SQLite
    conn = sqlite3.connect('campus_feedback.db')
    c = conn.cursor()
    c.execute("INSERT INTO feedback (timestamp, raw_text, language, sentiment, aspect, urgency) VALUES (?, ?, ?, ?, ?, ?)",
              (datetime.now(), text, language, ai_json.get('sentiment'), ai_json.get('aspect'), ai_json.get('urgency')))
    row_id = c.lastrowid
    conn.commit()
    
    # Store in Chroma
    collection.add(
        embeddings=[embedding],
        documents=[text],
        metadatas=[{"sentiment": ai_json.get('sentiment'), "aspect": ai_json.get('aspect')}],
        ids=[str(row_id)]
    )
```

### Module 4: Evaluation & Bias Metrics (`src/evaluation.py`)
**Goal:** Track system health, compute F1 scores, and monitor the per-language performance gap.

```python
from sklearn.metrics import f1_score
import pandas as pd

def calculate_metrics(true_labels, predicted_labels, languages):
    """
    Takes lists of true labels, predictions, and languages to calculate F1
    and measure cross-language fairness.
    """
    df = pd.DataFrame({
        'true': true_labels, 
        'pred': predicted_labels, 
        'lang': languages
    })
    
    # Overall F1
    global_f1 = f1_score(df['true'], df['pred'], average='macro')
    
    # Language Gap Analysis
    lang_scores = {}
    for lang in df['lang'].unique():
        subset = df[df['lang'] == lang]
        lang_scores[lang] = f1_score(subset['true'], subset['pred'], average='macro')
        
    return {"global_f1": global_f1, "language_breakdown": lang_scores}
```

### Module 5: Streamlit Application (`app.py`)
**Goal:** The frontend interface tying it all together.

```python
import streamlit as st
from src.llm_engine import analyze_feedback
from src.embedding_engine import get_embedding
from src.db_manager import init_relational_db, store_feedback
from langdetect import detect

# Initialize DB on startup
init_relational_db()

st.title("Multilingual Campus Feedback Analyzer")

tab1, tab2 = st.tabs(["Student Input", "Admin Dashboard"])

with tab1:
    st.subheader("Submit Feedback")
    user_text = st.text_area("Write your feedback in English, Hindi, or Tamil:")
    
    if st.button("Submit"):
        with st.spinner("Analyzing securely on local CPU..."):
            # 1. Detect language
            lang = detect(user_text)
            
            # 2. Get LLM JSON
            ai_results = analyze_feedback(user_text)
            
            # 3. Get Embeddings
            vector = get_embedding(user_text)
            
            # 4. Store
            store_feedback(user_text, lang, ai_results, vector)
            
            st.success("Feedback submitted successfully!")
            st.json(ai_results) # Show the student what was extracted

with tab2:
    st.subheader("Admin Dashboard")
    st.write("Visualizations, semantic search, and metrics go here.")
    # Read from SQLite to build charts using st.bar_chart()
    # Read from Chroma to build the semantic search bar
```

---

## 4. Execution Plan
1. Ensure Python 3.9+ is installed.
2. Install dependencies: `pip install streamlit ollama sentence-transformers chromadb langdetect pandas scikit-learn`.
3. Open a terminal and run `ollama run qwen2.5:1.5b`.
4. Open a second terminal, navigate to your root directory, and run `streamlit run app.py`.