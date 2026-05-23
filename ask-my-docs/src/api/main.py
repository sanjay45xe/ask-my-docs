"""
main.py
-------
FastAPI application exposing the RAG pipeline via REST endpoints.

Endpoints:
  POST /query      — Ask a question, get answer + citations
  POST /ingest     — Upload and ingest a document
  GET  /health     — Health check
  POST /evaluate   — Run evaluation on test queries
  GET  /docs       — Auto-generated API docs (FastAPI built-in)
"""

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from src.api.rag_pipeline import RAGPipeline
from src.ingestion.document_loader import load_documents
from src.ingestion.chunker import chunk_documents
from src.retrieval.hybrid_retriever import HybridRetriever

# --- Paths from env ---
VECTOR_DIR = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
BM25_PATH = os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl")
DOCS_DIR = os.getenv("DOCUMENTS_PATH", "data/sample_docs")

# --- Global pipeline instance ---
pipeline: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load indexes on startup."""
    global pipeline
    pipeline = RAGPipeline()
    try:
        pipeline.load(VECTOR_DIR, BM25_PATH)
        logger.info("Pipeline loaded successfully.")
    except FileNotFoundError:
        logger.warning(
            "No index found. Ingest documents first via POST /ingest or run scripts/ingest_docs.py"
        )
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Ask My Docs",
    description="Production RAG API with hybrid retrieval, reranking, and citation enforcement.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request/Response Models ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

    class Config:
        json_schema_extra = {
            "example": {"question": "What is the refund policy?", "top_k": 5}
        }


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    has_citations: bool
    num_chunks_retrieved: int


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    model: str


# ─── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check if the API is running and indexes are loaded."""
    return {
        "status": "ok",
        "index_loaded": pipeline is not None and pipeline.retriever.bm25_retriever.bm25 is not None,
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Ask a question against your ingested documents.
    Returns an answer with citations and source chunks.
    """
    if pipeline is None or pipeline.retriever.bm25_retriever.bm25 is None:
        raise HTTPException(
            status_code=503,
            detail="No documents indexed. POST to /ingest first.",
        )

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = pipeline.query(request.question)
        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            has_citations=result["has_citations"],
            num_chunks_retrieved=len(result["retrieved_chunks"]),
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    """
    Upload a PDF, TXT, or Markdown file and add it to the index.
    Triggers a full re-index in the background.
    """
    allowed_types = {".pdf", ".txt", ".md", ".markdown"}
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {allowed_types}",
        )

    # Save uploaded file to docs directory
    docs_path = Path(DOCS_DIR)
    docs_path.mkdir(parents=True, exist_ok=True)
    save_path = docs_path / file.filename

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"Uploaded: {file.filename}")

    # Re-index all documents
    background_tasks.add_task(_reindex_all)

    return JSONResponse(
        content={
            "message": f"File '{file.filename}' uploaded. Re-indexing in background...",
            "filename": file.filename,
        }
    )


@app.post("/evaluate")
async def evaluate(test_file: str = "src/evaluation/test_queries.json"):
    """Run the evaluation pipeline on golden test queries."""
    try:
        from src.evaluation.evaluator import run_evaluation
        results = run_evaluation(pipeline, test_file)
        return results
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─── Background Task ────────────────────────────────────────────────────────

async def _reindex_all():
    """Reload all documents and rebuild indexes."""
    global pipeline
    try:
        logger.info("Re-indexing all documents...")
        documents = load_documents(DOCS_DIR)
        chunks = chunk_documents(
            documents,
            chunk_size=int(os.getenv("CHUNK_SIZE", 512)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 64)),
        )

        new_retriever = HybridRetriever()
        new_retriever.build(chunks)
        new_retriever.save(VECTOR_DIR, BM25_PATH)

        pipeline.retriever = new_retriever
        logger.info(f"Re-indexed {len(chunks)} chunks from {len(documents)} documents.")
    except Exception as e:
        logger.error(f"Re-indexing failed: {e}")
