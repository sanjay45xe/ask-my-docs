"""
bm25_retriever.py
-----------------
BM25 (Best Match 25) sparse retrieval.

BM25 is a probabilistic ranking function that excels at exact keyword
matching — great for product names, IDs, technical terms, and jargon
that semantic search may miss.

How BM25 works (for your resume explanation):
  - Scores documents by term frequency (TF) and inverse document frequency (IDF)
  - TF is saturated (bounded) — prevents very frequent terms from dominating
  - IDF rewards terms that appear in few documents (more discriminative)
  - Document length normalization prevents long docs from always winning
"""

import pickle
import string
from pathlib import Path
from typing import List, Dict, Any

import nltk
from loguru import logger
from rank_bm25 import BM25Okapi  # "Okapi" = the standard BM25 variant


def _ensure_nltk():
    """Download NLTK tokenizer data if not already present."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        logger.info("Downloading NLTK punkt tokenizer...")
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


class BM25Retriever:
    """
    Wrapper around rank_bm25 for document retrieval.

    Usage:
        retriever = BM25Retriever()
        retriever.build(chunks)
        retriever.save("data/bm25.pkl")
        retriever.load("data/bm25.pkl")
        results = retriever.search("what is the return policy?", top_k=25)
    """

    def __init__(self):
        _ensure_nltk()
        self.bm25: BM25Okapi = None
        self.chunks: List[Dict[str, Any]] = []
        self._stopwords = set(nltk.corpus.stopwords.words("english"))

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Tokenize all chunks and build the BM25 index.

        Args:
            chunks: List of chunk dicts from chunker.py
        """
        if not chunks:
            raise ValueError("No chunks to index")

        self.chunks = chunks
        tokenized_corpus = [self._tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 index built: {len(chunks)} documents")

    def search(self, query: str, top_k: int = 25) -> List[Dict[str, Any]]:
        """
        Retrieve top-k chunks by BM25 score.

        Returns chunk dicts with added 'bm25_score' and 'bm25_rank' fields.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build() or load() first.")

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score (descending)
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] == 0:
                continue  # Skip zero-score results
            chunk = {**self.chunks[idx]}
            chunk["bm25_score"] = float(scores[idx])
            chunk["bm25_rank"] = rank + 1
            results.append(chunk)

        return results

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text: lowercase, remove punctuation, remove stopwords.
        Keeping this simple and fast.
        """
        # Lowercase
        text = text.lower()
        # Tokenize by words
        tokens = nltk.word_tokenize(text)
        # Remove punctuation and stopwords
        tokens = [
            t for t in tokens
            if t not in string.punctuation and t not in self._stopwords and len(t) > 1
        ]
        return tokens

    def save(self, path: str) -> None:
        """Save BM25 index and chunks to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
        logger.info(f"BM25 index saved to {path}")

    def load(self, path: str) -> None:
        """Load BM25 index and chunks from disk."""
        if not Path(path).exists():
            raise FileNotFoundError(f"BM25 index not found: {path}")
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]
        logger.info(f"BM25 index loaded: {len(self.chunks)} documents")
