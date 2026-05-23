"""
vector_retriever.py
-------------------
Dense vector retrieval using FAISS.

This is a thin wrapper that delegates to EmbedderAndIndex.
Separating it keeps responsibilities clean:
  - embedder.py  → builds and manages the index
  - vector_retriever.py → retrieval interface (mirrors BM25Retriever API)

This symmetry makes hybrid_retriever.py much cleaner.
"""

from typing import List, Dict, Any
from loguru import logger

from src.ingestion.embedder import EmbedderAndIndex


class VectorRetriever:
    """
    Dense retrieval using FAISS + sentence-transformers.

    Mirrors the BM25Retriever interface so both can be used
    interchangeably in the hybrid retriever.

    Usage:
        retriever = VectorRetriever()
        retriever.load("data/faiss_index")
        results = retriever.search("what is the return policy?", top_k=25)
    """

    def __init__(self, model_name: str = None):
        self._index = EmbedderAndIndex(model_name=model_name)

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """Build the FAISS index from chunks."""
        self._index.build(chunks)

    def search(self, query: str, top_k: int = 25) -> List[Dict[str, Any]]:
        """
        Search for semantically similar chunks.

        Returns chunk dicts with 'vector_score' and 'vector_rank' fields.
        """
        return self._index.search(query, top_k=top_k)

    def save(self, path: str) -> None:
        """Save FAISS index to directory."""
        self._index.save(path)

    def load(self, path: str) -> None:
        """Load FAISS index from directory."""
        self._index.load(path)
