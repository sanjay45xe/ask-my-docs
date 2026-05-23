"""
rag_pipeline.py
---------------
End-to-end RAG orchestrator. Connects all components:
  1. Hybrid retrieval (BM25 + vector)
  2. Cross-encoder reranking
  3. LLM generation with citation enforcement
  4. Citation validation
"""

import os
import re
from typing import List, Dict, Any, Optional

from loguru import logger
from openai import OpenAI

from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import CrossEncoderReranker


CITATION_SYSTEM_PROMPT = """You are a precise document assistant. Answer questions using ONLY the provided context chunks.

RULES YOU MUST FOLLOW:
1. Every factual claim MUST be followed by a citation in this exact format: [Source: filename, chunk N]
2. If you use information from multiple chunks, cite each one.
3. If the answer is not in the context, say: "I don't have enough information in the provided documents to answer this."
4. Do NOT make up information. Do NOT use prior knowledge outside the context.
5. Be concise and direct.

CITATION FORMAT EXAMPLE:
"The return policy allows 30 days for a full refund [Source: policy.pdf, chunk 3]. Items must be in original packaging [Source: policy.pdf, chunk 5]."
"""


class RAGPipeline:
    """
    Full RAG pipeline: retrieve → rerank → generate → validate citations.

    Usage:
        pipeline = RAGPipeline()
        pipeline.load("data/faiss_index", "data/bm25.pkl")
        result = pipeline.query("What is the refund policy?")
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(
        self,
        hybrid_top_k: int = 50,
        rerank_top_k: int = 5,
        llm_model: str = None,
    ):
        self.hybrid_top_k = hybrid_top_k
        self.rerank_top_k = rerank_top_k
        self.llm_model = llm_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        self.retriever = HybridRetriever()
        self.reranker = CrossEncoderReranker()
        self._openai_client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._openai_client is None:
            self._openai_client = OpenAI(
                base_url="http://localhost:11434/v1",
                api_key="ollama"
            )
        return self._openai_client

    def load(self, vector_dir: str, bm25_path: str) -> None:
        """Load indexes from disk."""
        self.retriever.load(vector_dir, bm25_path)
        logger.info("RAG pipeline ready.")

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run a full RAG query.

        Returns:
        {
            "question": str,
            "answer": str,
            "sources": [{"source": "file.pdf", "chunk_index": 3, "text": "..."}],
            "has_citations": bool,
            "retrieved_chunks": [...],   # for debugging
        }
        """
        # Step 1: Hybrid retrieval
        candidates = self.retriever.search(question, top_k=self.hybrid_top_k)
        logger.info(f"Retrieved {len(candidates)} candidates")

        # Step 2: Cross-encoder reranking
        top_chunks = self.reranker.rerank(question, candidates, top_k=self.rerank_top_k)
        logger.info(f"Reranked to top {len(top_chunks)}")

        # Step 3: Build context string with chunk labels
        context = self._build_context(top_chunks)

        # Step 4: LLM generation
        answer = self._generate(question, context)

        # Step 5: Validate citations
        has_citations = self._validate_citations(answer)
        if not has_citations:
            logger.warning("Answer missing citations — re-prompting...")
            answer = self._force_citations(question, context, answer)
            has_citations = self._validate_citations(answer)

        # Step 6: Extract cited sources for UI display
        sources = self._extract_sources(answer, top_chunks)

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "has_citations": has_citations,
            "retrieved_chunks": top_chunks,
        }

    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format chunks into a numbered context block."""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk.get("metadata", {})
            source = meta.get("source", "unknown")
            chunk_idx = meta.get("chunk_index", i)
            page = meta.get("page", "")
            page_str = f", page {page}" if page else ""
            parts.append(
                f"[Chunk {i} | Source: {source}, chunk {chunk_idx}{page_str}]\n{chunk['text']}"
            )
        return "\n\n---\n\n".join(parts)

    def _generate(self, question: str, context: str) -> str:
        """Call the LLM with context and citation instructions."""
        user_message = f"""CONTEXT DOCUMENTS:
{context}

QUESTION: {question}

Remember: Cite every claim with [Source: filename, chunk N]."""

        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": CITATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,  # Low temp for factual accuracy
            max_tokens=1000,
        )
        return response.choices[0].message.content

    def _force_citations(self, question: str, context: str, draft: str) -> str:
        """Re-prompt if the first answer lacked citations."""
        retry_message = f"""Your previous answer was missing citations:

PREVIOUS ANSWER: {draft}

CONTEXT DOCUMENTS:
{context}

QUESTION: {question}

Rewrite the answer. You MUST add [Source: filename, chunk N] after every factual claim. This is mandatory."""

        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": CITATION_SYSTEM_PROMPT},
                {"role": "user", "content": retry_message},
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        return response.choices[0].message.content

    def _validate_citations(self, answer: str) -> bool:
        """Check if the answer contains at least one citation."""
        pattern = r"\[Source:\s*.+?,\s*chunk\s*\d+\]"
        return bool(re.search(pattern, answer, re.IGNORECASE))

    def _extract_sources(
        self, answer: str, chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract the sources actually cited in the answer."""
        cited_chunks = re.findall(
            r"\[Source:\s*(.+?),\s*chunk\s*(\d+)\]", answer, re.IGNORECASE
        )

        sources = []
        seen = set()
        for source_name, chunk_num in cited_chunks:
            key = (source_name.strip(), chunk_num)
            if key in seen:
                continue
            seen.add(key)

            # Try to find the matching chunk
            matching = next(
                (
                    c for c in chunks
                    if c.get("metadata", {}).get("source", "").lower()
                    == source_name.strip().lower()
                ),
                None,
            )

            sources.append({
                "source": source_name.strip(),
                "chunk_index": int(chunk_num),
                "text": matching["text"][:300] + "..." if matching else "",
            })

        return sources
