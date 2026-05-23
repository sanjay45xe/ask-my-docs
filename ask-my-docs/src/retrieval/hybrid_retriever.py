"""
hybrid_retriever.py
-------------------
Combines BM25 (sparse) and vector (dense) retrieval using
Reciprocal Rank Fusion (RRF).

WHY HYBRID RETRIEVAL?
─────────────────────
  BM25 (keyword):     Great for exact matches, IDs, rare terms, jargon.
                      Fails on paraphrases ("cheap" vs "affordable").

  Vector (semantic):  Great for meaning and context.
                      Fails on rare/novel terms not seen during training.

  Hybrid:             Gets the best of both. Consistently outperforms
                      either retriever alone on most benchmarks.

WHY RRF (Reciprocal Rank Fusion)?
──────────────────────────────────
  Naively averaging scores doesn't work — BM25 scores (e.g. 12.4) and
  cosine similarity scores (e.g. 0.83) live on different scales and
  distributions.

  RRF bypasses this by only using RANKS (1st, 2nd, 3rd...), not raw scores:

    rrf_score(doc) = Σ 1 / (k + rank_in_list)

  where k=60 is a constant that dampens the impact of very high ranks.

  This is scale-invariant and surprisingly effective.
"""

from collections import defaultdict
from typing import List, Dict, Any, Optional

from loguru import logger

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_retriever import VectorRetriever


class HybridRetriever:
    """
    Retrieves candidates from both BM25 and vector search,
    then fuses the ranked lists using Reciprocal Rank Fusion.

    Usage:
        retriever = HybridRetriever()
        retriever.load_indexes("data/faiss_index", "data/bm25.pkl")
        results = retriever.search("what is the refund policy?", top_k=50)
    """

    def __init__(
        self,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
        rrf_k: int = 60,
    ):
        """
        Args:
            bm25_weight:   Weight for BM25 results in fusion (0–1)
            vector_weight: Weight for vector results in fusion (0–1)
            rrf_k:         RRF constant (60 is standard; higher = flatter curve)
        """
        self.bm25_retriever = BM25Retriever()
        self.vector_retriever = VectorRetriever()
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.rrf_k = rrf_k

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """Build both indexes from the same chunk list."""
        logger.info("Building BM25 index...")
        self.bm25_retriever.build(chunks)
        logger.info("Building vector index...")
        self.vector_retriever.build(chunks)
        logger.info("Hybrid retriever ready.")

    def search(
        self,
        query: str,
        top_k: int = 50,
        bm25_candidates: int = None,
        vector_candidates: int = None,
    ) -> List[Dict[str, Any]]:
        """
        Run hybrid retrieval and return RRF-fused ranked results.

        Args:
            query:             The user's question
            top_k:             How many results to return after fusion
            bm25_candidates:   Candidates from BM25 (default: top_k * 2)
            vector_candidates: Candidates from vector search (default: top_k * 2)

        Returns:
            List of chunks sorted by RRF score (highest first),
            each with 'rrf_score', 'bm25_rank', 'vector_rank' fields.
        """
        candidates = bm25_candidates or top_k * 2
        vec_cands = vector_candidates or top_k * 2

        # Run both retrievers in parallel (sequential here for simplicity)
        bm25_results = self.bm25_retriever.search(query, top_k=candidates)
        vector_results = self.vector_retriever.search(query, top_k=vec_cands)

        logger.debug(
            f"Pre-fusion: BM25={len(bm25_results)}, Vector={len(vector_results)}"
        )

        # Fuse using RRF
        fused = self._reciprocal_rank_fusion(bm25_results, vector_results, top_k)

        logger.debug(f"Post-fusion: {len(fused)} results")
        return fused

    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        Merge two ranked lists using RRF scoring.

        For each document:
            rrf_score = w_bm25 * (1 / (k + bm25_rank))
                      + w_vec  * (1 / (k + vector_rank))

        Documents only in one list still get a partial score.
        """
        # Build lookup: chunk_id → chunk data
        # Use text hash as a stable chunk ID
        chunk_lookup: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = defaultdict(float)
        bm25_ranks: Dict[str, int] = {}
        vector_ranks: Dict[str, int] = {}

        def _chunk_id(chunk: Dict) -> str:
            """Stable ID from source + chunk_index."""
            meta = chunk.get("metadata", {})
            return f"{meta.get('source','unknown')}::{meta.get('chunk_index', hash(chunk['text']))}"

        # Accumulate BM25 RRF scores
        for chunk in bm25_results:
            cid = _chunk_id(chunk)
            rank = chunk.get("bm25_rank", 0)
            bm25_ranks[cid] = rank
            rrf_scores[cid] += self.bm25_weight * (1.0 / (self.rrf_k + rank))
            chunk_lookup[cid] = chunk

        # Accumulate vector RRF scores
        for chunk in vector_results:
            cid = _chunk_id(chunk)
            rank = chunk.get("vector_rank", 0)
            vector_ranks[cid] = rank
            rrf_scores[cid] += self.vector_weight * (1.0 / (self.rrf_k + rank))
            chunk_lookup[cid] = chunk

        # Sort by RRF score and return top_k
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

        results = []
        for rank, cid in enumerate(sorted_ids):
            chunk = {**chunk_lookup[cid]}
            chunk["rrf_score"] = rrf_scores[cid]
            chunk["bm25_rank"] = bm25_ranks.get(cid, None)
            chunk["vector_rank"] = vector_ranks.get(cid, None)
            chunk["hybrid_rank"] = rank + 1
            results.append(chunk)

        return results

    def save(self, vector_dir: str, bm25_path: str) -> None:
        """Save both indexes."""
        self.vector_retriever.save(vector_dir)
        self.bm25_retriever.save(bm25_path)

    def load(self, vector_dir: str, bm25_path: str) -> None:
        """Load both indexes from disk."""
        self.bm25_retriever.load(bm25_path)
        self.vector_retriever.load(vector_dir)
        logger.info("Hybrid retriever loaded.")
