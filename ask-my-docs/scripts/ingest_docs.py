"""
ingest_docs.py
--------------
CLI script to ingest documents and build search indexes.

Usage:
    python scripts/ingest_docs.py
    python scripts/ingest_docs.py --docs_dir path/to/your/docs
    python scripts/ingest_docs.py --chunk_size 512 --chunk_overlap 64
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from src.ingestion.document_loader import load_documents
from src.ingestion.chunker import chunk_documents
from src.retrieval.hybrid_retriever import HybridRetriever


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG index.")
    parser.add_argument(
        "--docs_dir",
        default=os.getenv("DOCUMENTS_PATH", "data/sample_docs"),
        help="Directory containing documents to ingest",
    )
    parser.add_argument(
        "--vector_dir",
        default=os.getenv("FAISS_INDEX_PATH", "data/faiss_index"),
        help="Where to save the FAISS index",
    )
    parser.add_argument(
        "--bm25_path",
        default=os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"),
        help="Where to save the BM25 index",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=int(os.getenv("CHUNK_SIZE", 512)),
        help="Max characters per chunk",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=int(os.getenv("CHUNK_OVERLAP", 64)),
        help="Overlap between chunks",
    )
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("ASK MY DOCS — INGESTION PIPELINE")
    logger.info("=" * 50)
    logger.info(f"Docs directory : {args.docs_dir}")
    logger.info(f"Chunk size     : {args.chunk_size} chars")
    logger.info(f"Chunk overlap  : {args.chunk_overlap} chars")

    # Step 1: Load documents
    logger.info("\n[1/3] Loading documents...")
    documents = load_documents(args.docs_dir)
    if not documents:
        logger.error(f"No documents found in {args.docs_dir}")
        logger.info(f"Add PDF, TXT, or Markdown files to {args.docs_dir}/ and retry.")
        sys.exit(1)
    logger.info(f"Loaded {len(documents)} documents")

    # Step 2: Chunk documents
    logger.info("\n[2/3] Chunking documents...")
    chunks = chunk_documents(documents, args.chunk_size, args.chunk_overlap)
    logger.info(f"Created {len(chunks)} chunks")

    # Step 3: Build and save indexes
    logger.info("\n[3/3] Building indexes (this may take a few minutes)...")
    retriever = HybridRetriever()
    retriever.build(chunks)
    retriever.save(args.vector_dir, args.bm25_path)

    logger.info("\n" + "=" * 50)
    logger.info("✅ INGESTION COMPLETE!")
    logger.info(f"   Documents : {len(documents)}")
    logger.info(f"   Chunks    : {len(chunks)}")
    logger.info(f"   Vector index → {args.vector_dir}")
    logger.info(f"   BM25 index   → {args.bm25_path}")
    logger.info("\nNext step: uvicorn src.api.main:app --reload")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
