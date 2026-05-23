"""
embedder.py
-----------
Generates dense vector embeddings for chunks and stores them in a FAISS index.
Uses sentence-transformers (free, local) by default.
Swap EMBEDDING_MODEL in .env to use OpenAI embeddings.
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm


class EmbedderAndIndex:
    """
    Handles embedding generation and FAISS index management.

    Usage:
        embedder = EmbedderAndIndex()
        embedder.build(chunks)          # Build index from chunks
        embedder.save("data/")          # Persist to disk
        embedder.load("data/")          # Load from disk
        results = embedder.search(query_text, top_k=25)
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
        self._model = None
        self.index = None
        self.chunks: List[Dict[str, Any]] = []
        self.dimension: int = 0

    @property
    def model(self):
        """Lazy-load the embedding model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self.dimension = self._model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded. Embedding dimension: {self.dimension}")
        return self._model

    def build(self, chunks: List[Dict[str, Any]], batch_size: int = 64) -> None:
        """
        Embed all chunks and build a FAISS index.

        Args:
            chunks:     List of chunk dicts from chunker.py
            batch_size: How many chunks to embed at once
        """
        import faiss

        if not chunks:
            raise ValueError("No chunks provided to build index")

        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        logger.info(f"Embedding {len(texts)} chunks in batches of {batch_size}...")
        all_embeddings = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
            batch = texts[i : i + batch_size]
            embeddings = self.model.encode(
                batch,
                normalize_embeddings=True,  # Cosine similarity via inner product
                show_progress_bar=False,
            )
            all_embeddings.append(embeddings)

        embeddings_matrix = np.vstack(all_embeddings).astype("float32")

        # Build FAISS flat index (exact search, good for < 1M docs)
        # For scale, swap to IndexIVFFlat or IndexHNSWFlat
        self.dimension = embeddings_matrix.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine)
        self.index.add(embeddings_matrix)

        logger.info(f"FAISS index built: {self.index.ntotal} vectors, dim={self.dimension}")

    def search(self, query: str, top_k: int = 25) -> List[Dict[str, Any]]:
        """
        Search the FAISS index for the most similar chunks.

        Returns list of chunk dicts with added 'score' and 'rank' fields.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() or load() first.")

        import faiss

        query_embedding = self.model.encode(
            [query], normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            chunk = {**self.chunks[idx]}
            chunk["vector_score"] = float(score)
            chunk["vector_rank"] = rank + 1
            results.append(chunk)

        return results

    def embed_query(self, query: str) -> np.ndarray:
        """Get the raw embedding vector for a query string."""
        return self.model.encode([query], normalize_embeddings=True)[0]

    def save(self, save_dir: str) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        import faiss

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(save_path / "faiss.index"))

        with open(save_path / "chunks.pkl", "wb") as f:
            pickle.dump(
                {"chunks": self.chunks, "dimension": self.dimension, "model_name": self.model_name},
                f,
            )

        logger.info(f"Index saved to {save_dir}")

    def load(self, save_dir: str) -> None:
        """Load a previously saved FAISS index and chunk metadata."""
        import faiss

        save_path = Path(save_dir)

        index_file = save_path / "faiss.index"
        chunks_file = save_path / "chunks.pkl"

        if not index_file.exists() or not chunks_file.exists():
            raise FileNotFoundError(
                f"Index files not found in {save_dir}. Run ingestion first."
            )

        self.index = faiss.read_index(str(index_file))

        with open(chunks_file, "rb") as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.dimension = data["dimension"]
            self.model_name = data.get("model_name", self.model_name)

        logger.info(f"Index loaded: {self.index.ntotal} vectors from {save_dir}")
