# 📚 Ask My Docs — Production RAG System

A domain-specific **Retrieval-Augmented Generation (RAG)** application featuring hybrid retrieval, cross-encoder reranking, citation enforcement, and a CI-gated evaluation pipeline.

> **Resume-worthy enterprise AI project** demonstrating the most in-demand pattern in production AI systems.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│              Query Processing               │
│  - Query cleaning & expansion               │
└─────────────┬───────────────────────────────┘
              │
    ┌─────────┴──────────┐
    ▼                    ▼
┌──────────┐      ┌──────────────┐
│  BM25    │      │ Vector Search│
│ (Sparse) │      │  (Dense)     │
│ keyword  │      │  semantic    │
└──────────┘      └──────────────┘
    │                    │
    └─────────┬──────────┘
              ▼
    ┌──────────────────┐
    │  Hybrid Fusion   │  ← Reciprocal Rank Fusion
    │  (RRF Scoring)   │
    └────────┬─────────┘
             ▼
    ┌──────────────────┐
    │  Cross-Encoder   │  ← Reranks top-k candidates
    │   Reranking      │
    └────────┬─────────┘
             ▼
    ┌──────────────────┐
    │  LLM Generation  │  ← GPT/Claude with context
    │ + Citation Guard │  ← Enforces [Source: X] format
    └────────┬─────────┘
             ▼
    ┌──────────────────┐
    │  Answer + Citations│
    └──────────────────┘
```

## 🚀 Features

| Feature | Description |
|---|---|
| **Hybrid Retrieval** | BM25 (keyword) + FAISS (semantic) with Reciprocal Rank Fusion |
| **Cross-Encoder Reranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` for precision re-scoring |
| **Citation Enforcement** | LLM is instructed + validated to always cite `[Source: filename, p.X]` |
| **Evaluation Pipeline** | RAGAS metrics: faithfulness, answer relevancy, context precision |
| **CI Integration** | GitHub Actions auto-runs eval on every PR; fails if scores drop |
| **REST API** | FastAPI with `/query`, `/ingest`, `/evaluate` endpoints |
| **Web UI** | Clean chat interface with source highlighting |

---

## 📁 Project Structure

```
ask-my-docs/
├── src/
│   ├── ingestion/
│   │   ├── document_loader.py      # PDF, TXT, MD loader
│   │   ├── chunker.py              # Recursive + semantic chunking
│   │   └── embedder.py             # Embedding generation + FAISS index
│   ├── retrieval/
│   │   ├── bm25_retriever.py       # BM25 sparse retrieval
│   │   ├── vector_retriever.py     # FAISS dense retrieval
│   │   └── hybrid_retriever.py     # RRF fusion of both
│   ├── reranking/
│   │   └── cross_encoder.py        # Cross-encoder reranking
│   ├── evaluation/
│   │   ├── evaluator.py            # RAGAS-based evaluation
│   │   └── test_queries.json       # Golden Q&A pairs for eval
│   └── api/
│       ├── main.py                 # FastAPI application
│       └── rag_pipeline.py         # End-to-end RAG orchestrator
├── frontend/
│   └── index.html                  # Chat UI
├── tests/
│   ├── test_retrieval.py
│   ├── test_reranking.py
│   └── test_pipeline.py
├── scripts/
│   ├── ingest_docs.py              # CLI ingestion script
│   └── run_eval.py                 # CLI evaluation script
├── data/
│   └── sample_docs/                # Drop your docs here
├── .github/
│   └── workflows/
│       └── eval_ci.yml             # CI/CD evaluation gate
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set environment variables
```bash
cp .env.example .env
# Edit .env with your OpenAI API key
```

### 3. Ingest your documents
```bash
python scripts/ingest_docs.py --docs_dir data/sample_docs/
```

### 4. Start the API
```bash
uvicorn src.api.main:app --reload --port 8000
```

### 5. Open the UI
```
Open frontend/index.html in your browser
(or serve: python -m http.server 3000 --directory frontend)
```

### 6. Query it!
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

---

## 📊 Evaluation Metrics

The CI pipeline measures:

| Metric | Description | Target |
|---|---|---|
| **Faithfulness** | Are answers grounded in retrieved context? | ≥ 0.85 |
| **Answer Relevancy** | Does the answer address the question? | ≥ 0.80 |
| **Context Precision** | Are retrieved chunks actually useful? | ≥ 0.75 |
| **Citation Rate** | % answers with proper citations | ≥ 0.95 |

---

## 🔧 Key Design Decisions

### Why Hybrid Retrieval?
- **BM25** excels at exact keyword matches (product names, IDs, jargon)
- **Vector search** excels at semantic similarity (paraphrases, concepts)
- **RRF fusion** combines ranked lists without needing score normalization

### Why Cross-Encoder Reranking?
- Bi-encoders (vector search) encode query and doc independently → fast but less precise
- Cross-encoders see query+doc together → slower but significantly more accurate
- We retrieve top-50 with hybrid, then rerank to top-5 with cross-encoder

### Citation Enforcement
- System prompt instructs LLM to cite every claim
- Post-generation validator checks citation presence
- If citations missing, re-prompts or flags the response

---

## 🧪 Running Tests
```bash
pytest tests/ -v
```

## 📈 Running Evaluation
```bash
python scripts/run_eval.py --test_file src/evaluation/test_queries.json
```

---

## 🛠️ Tech Stack

- **LLM**: OpenAI GPT-4o-mini (swappable to any LLM)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB**: FAISS (local) — swap to Pinecone/Weaviate for prod
- **Sparse Retrieval**: `rank_bm25`
- **Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Evaluation**: RAGAS
- **API**: FastAPI
- **CI**: GitHub Actions
