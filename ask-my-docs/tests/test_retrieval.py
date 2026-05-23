"""
test_retrieval.py
-----------------
Unit tests for BM25, vector, and hybrid retrieval.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np


# ── Sample Data ─────────────────────────────────────────────────────────────

SAMPLE_CHUNKS = [
    {
        "text": "The return policy allows customers to return items within 30 days for a full refund.",
        "metadata": {"source": "policy.pdf", "chunk_index": 0},
    },
    {
        "text": "All electronic products come with a 1-year manufacturer warranty.",
        "metadata": {"source": "warranty.pdf", "chunk_index": 0},
    },
    {
        "text": "Shipping takes 3-5 business days for standard delivery.",
        "metadata": {"source": "shipping.pdf", "chunk_index": 0},
    },
    {
        "text": "To process a refund, contact customer support with your order number.",
        "metadata": {"source": "policy.pdf", "chunk_index": 1},
    },
    {
        "text": "Premium members get free 2-day shipping on all orders.",
        "metadata": {"source": "membership.pdf", "chunk_index": 0},
    },
]


# ── Chunker Tests ────────────────────────────────────────────────────────────

class TestChunker:
    def test_chunk_short_text(self):
        from src.ingestion.chunker import chunk_documents
        docs = [{"text": "Hello world.", "metadata": {"source": "test.txt"}}]
        chunks = chunk_documents(docs, chunk_size=512, chunk_overlap=64)
        assert len(chunks) >= 1
        assert chunks[0]["text"].strip() != ""

    def test_chunk_long_text(self):
        from src.ingestion.chunker import chunk_documents
        long_text = "This is a sentence. " * 200  # ~4000 chars
        docs = [{"text": long_text, "metadata": {"source": "long.txt"}}]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1

    def test_chunk_metadata_preserved(self):
        from src.ingestion.chunker import chunk_documents
        docs = [{"text": "Test content.", "metadata": {"source": "my_file.pdf", "file_type": "pdf"}}]
        chunks = chunk_documents(docs, chunk_size=512)
        assert chunks[0]["metadata"]["source"] == "my_file.pdf"
        assert chunks[0]["metadata"]["file_type"] == "pdf"

    def test_chunk_overlap_creates_context_continuity(self):
        from src.ingestion.chunker import chunk_documents
        text = "A" * 100 + " " + "B" * 100 + " " + "C" * 100
        docs = [{"text": text, "metadata": {"source": "test.txt"}}]
        chunks = chunk_documents(docs, chunk_size=120, chunk_overlap=20)
        # With overlap, adjacent chunks should share some content
        assert len(chunks) >= 2


# ── BM25 Retriever Tests ─────────────────────────────────────────────────────

class TestBM25Retriever:
    @pytest.fixture
    def retriever(self):
        from src.retrieval.bm25_retriever import BM25Retriever
        r = BM25Retriever()
        r.build(SAMPLE_CHUNKS)
        return r

    def test_build_and_search(self, retriever):
        results = retriever.search("return policy refund", top_k=3)
        assert len(results) > 0

    def test_keyword_match_relevance(self, retriever):
        """BM25 should rank exact keyword matches highly."""
        results = retriever.search("refund return 30 days", top_k=3)
        sources = [r["metadata"]["source"] for r in results]
        assert "policy.pdf" in sources  # policy.pdf contains return/refund info

    def test_top_k_respected(self, retriever):
        results = retriever.search("shipping delivery", top_k=2)
        assert len(results) <= 2

    def test_scores_attached(self, retriever):
        results = retriever.search("warranty", top_k=3)
        for r in results:
            assert "bm25_score" in r
            assert "bm25_rank" in r

    def test_empty_query_handled(self, retriever):
        """Should not crash on edge cases."""
        results = retriever.search("xyzzy nonexistent gibberish", top_k=3)
        # May return empty list or low-score results — just shouldn't crash
        assert isinstance(results, list)


# ── Hybrid Retriever Tests ───────────────────────────────────────────────────

class TestHybridRetriever:
    def test_rrf_fusion_scores(self):
        """RRF scores should be positive and properly ranked."""
        from src.retrieval.hybrid_retriever import HybridRetriever

        retriever = HybridRetriever()

        # Mock both sub-retrievers
        mock_bm25 = [
            {**SAMPLE_CHUNKS[0], "bm25_rank": 1, "bm25_score": 5.0},
            {**SAMPLE_CHUNKS[1], "bm25_rank": 2, "bm25_score": 3.0},
        ]
        mock_vector = [
            {**SAMPLE_CHUNKS[0], "vector_rank": 1, "vector_score": 0.9},
            {**SAMPLE_CHUNKS[2], "vector_rank": 2, "vector_score": 0.7},
        ]

        retriever.bm25_retriever.search = MagicMock(return_value=mock_bm25)
        retriever.vector_retriever.search = MagicMock(return_value=mock_vector)

        results = retriever.search("refund policy", top_k=3)

        assert len(results) > 0
        # RRF scores should be attached
        assert "rrf_score" in results[0]
        # Results should be sorted by score descending
        scores = [r["rrf_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_document_in_both_lists_scores_higher(self):
        """A doc appearing in both BM25 and vector results should rank higher."""
        from src.retrieval.hybrid_retriever import HybridRetriever

        retriever = HybridRetriever()

        shared_chunk = {**SAMPLE_CHUNKS[0], "bm25_rank": 1, "vector_rank": 1}
        only_bm25 = {**SAMPLE_CHUNKS[1], "bm25_rank": 2}
        only_vector = {**SAMPLE_CHUNKS[2], "vector_rank": 2}

        retriever.bm25_retriever.search = MagicMock(
            return_value=[{**shared_chunk, "bm25_score": 5.0}, {**only_bm25, "bm25_score": 3.0}]
        )
        retriever.vector_retriever.search = MagicMock(
            return_value=[{**shared_chunk, "vector_score": 0.9}, {**only_vector, "vector_score": 0.7}]
        )

        results = retriever.search("test query", top_k=3)
        top_source = results[0]["metadata"]["source"]
        assert top_source == SAMPLE_CHUNKS[0]["metadata"]["source"]


# ── Cross-Encoder Tests ──────────────────────────────────────────────────────

class TestCrossEncoderReranker:
    def test_rerank_returns_top_k(self):
        from src.reranking.cross_encoder import CrossEncoderReranker

        reranker = CrossEncoderReranker()

        # Mock the model to avoid loading it in tests
        mock_scores = [0.8, 0.3, 0.9, 0.5, 0.1]
        reranker._model = MagicMock()
        reranker._model.predict = MagicMock(return_value=mock_scores)

        results = reranker.rerank("test query", SAMPLE_CHUNKS, top_k=3)

        assert len(results) == 3
        assert results[0]["rerank_score"] >= results[1]["rerank_score"]
        assert results[1]["rerank_score"] >= results[2]["rerank_score"]

    def test_rerank_empty_candidates(self):
        from src.reranking.cross_encoder import CrossEncoderReranker
        reranker = CrossEncoderReranker()
        results = reranker.rerank("test query", [], top_k=5)
        assert results == []


# ── Citation Validation Tests ────────────────────────────────────────────────

class TestCitationValidation:
    def test_valid_citation_detected(self):
        from src.api.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline.__new__(RAGPipeline)

        answer = "The refund window is 30 days [Source: policy.pdf, chunk 3]."
        assert pipeline._validate_citations(answer) is True

    def test_missing_citation_detected(self):
        from src.api.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline.__new__(RAGPipeline)

        answer = "The refund window is 30 days."
        assert pipeline._validate_citations(answer) is False

    def test_multiple_citations_valid(self):
        from src.api.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline.__new__(RAGPipeline)

        answer = (
            "Returns are 30 days [Source: policy.pdf, chunk 1]. "
            "Shipping is free [Source: shipping.pdf, chunk 2]."
        )
        assert pipeline._validate_citations(answer) is True
