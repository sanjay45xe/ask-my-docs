"""
cross_encoder.py
----------------
Cross-encoder reranking for improved precision.

WHY RERANK?
───────────
  Hybrid retrieval gives us top-50 "probably relevant" chunks quickly.
  But bi-encoders (vector search) encode query and document SEPARATELY,
  which limits how well they capture query-document interactions.

  Cross-encoders see the query AND document TOGETHER:
    score = CrossEncoder(query + "[SEP]" + document)

  This joint encoding captures much richer relevance signals —
  at the cost of being ~100x slower (can't pre-compute doc embeddings).

  SOLUTION: Two-stage retrieval
    Stage 1 (Hybrid):       Fast, retrieves top-50 candidates
    Stage 2 (Cross-encoder): Slow but precise, reranks to top-5

  This is the industry-standard pattern for production RAG.

MODEL USED:
  cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on MS MARCO (passage retrieval benchmark)
  - Outputs a relevance score (-∞ to +∞), higher = more relevant
  - ~80MB, runs on CPU in ~50ms per (query, doc) pair
"""

import os
from typing import List, Dict, Any

from loguru import logger


class CrossEncoderReranker:
    """
    Reranks a list of candidate chunks using a cross-encoder model.

    Usage:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(query, candidates, top_k=5)
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv(
            "RERANK_MODEL", self.DEFAULT_MODEL
        )
        self._model = None

    @property
    def model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            logger.info(f"Loading cross-encoder: {self.model_name}")
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            logger.info("Cross-encoder loaded.")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Score each candidate against the query and return top-k.

        Args:
            query:      The user's question
            candidates: Candidate chunks from hybrid retrieval
            top_k:      Number of chunks to return after reranking

        Returns:
            List of chunk dicts sorted by cross-encoder score (highest first),
            each with 'rerank_score' and 'rerank_rank' added to metadata.
        """
        if not candidates:
            return []

        # Build (query, document) pairs for the cross-encoder
        pairs = [(query, chunk["text"]) for chunk in candidates]

        logger.debug(f"Cross-encoder scoring {len(pairs)} pairs...")

        # Score all pairs in one batch
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach scores and sort
        scored_chunks = []
        for chunk, score in zip(candidates, scores):
            enriched = {**chunk}
            enriched["rerank_score"] = float(score)
            scored_chunks.append(enriched)

        scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Add final rank
        top_chunks = scored_chunks[:top_k]
        for rank, chunk in enumerate(top_chunks):
            chunk["rerank_rank"] = rank + 1

        logger.debug(
            f"Reranked: top score={top_chunks[0]['rerank_score']:.3f}, "
            f"bottom={top_chunks[-1]['rerank_score']:.3f}"
        )

        return top_chunks
