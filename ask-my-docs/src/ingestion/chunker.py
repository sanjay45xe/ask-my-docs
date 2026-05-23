"""
chunker.py
----------
Splits documents into overlapping chunks suitable for embedding.

Strategy: Recursive character splitting — tries to split on paragraph
breaks first, then sentences, then words, never cutting mid-word.
Each chunk carries forward the source metadata for citation.
"""

import re
from typing import List, Dict, Any
from loguru import logger


def chunk_documents(
    documents: List[Dict[str, Any]],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Dict[str, Any]]:
    """
    Split a list of documents into smaller overlapping chunks.

    Args:
        documents:     Output from document_loader.load_documents()
        chunk_size:    Max characters per chunk (default 512)
        chunk_overlap: Characters of overlap between adjacent chunks

    Returns:
        List of chunk dicts:
        {
            "text": "chunk text...",
            "metadata": {
                "source": "file.pdf",
                "chunk_index": 3,
                "total_chunks": 12,
                "char_start": 1536,
                ...original metadata fields...
            }
        }
    """
    all_chunks = []

    for doc in documents:
        doc_chunks = _chunk_text(
            text=doc["text"],
            metadata=doc["metadata"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(doc_chunks)
        logger.debug(
            f"{doc['metadata']['source']}: "
            f"{len(doc['text'])} chars → {len(doc_chunks)} chunks"
        )

    logger.info(f"Total chunks created: {len(all_chunks)}")
    return all_chunks


def _chunk_text(
    text: str,
    metadata: Dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
) -> List[Dict[str, Any]]:
    """
    Recursively split text, preferring natural boundaries.
    Priority: paragraph → sentence → word → character
    """
    # Clean whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    raw_chunks = _recursive_split(text, chunk_size, chunk_overlap)

    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunk_text = chunk_text.strip()
        if not chunk_text:
            continue

        chunk_meta = {
            **metadata,
            "chunk_index": i,
            "total_chunks": len(raw_chunks),
            "char_start": text.find(chunk_text),
        }

        # Extract page number from text if present (PDFs)
        page_match = re.search(r"\[Page (\d+)\]", chunk_text)
        if page_match:
            chunk_meta["page"] = int(page_match.group(1))

        chunks.append({"text": chunk_text, "metadata": chunk_meta})

    return chunks


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: List[str] = None,
) -> List[str]:
    """
    Recursively split text using a priority list of separators.
    Falls back to the next separator if chunks are still too large.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    separator = separators[0]
    remaining_separators = separators[1:]

    if separator == "":
        # Base case: hard split by character count
        return _hard_split(text, chunk_size, chunk_overlap)

    splits = text.split(separator)
    chunks = []
    current_chunk = []
    current_len = 0

    for split in splits:
        split_len = len(split)

        if current_len + split_len + len(separator) > chunk_size and current_chunk:
            # Flush current chunk
            chunk_text = separator.join(current_chunk)
            if len(chunk_text) > chunk_size and remaining_separators:
                # Chunk still too large — recurse with finer separator
                chunks.extend(
                    _recursive_split(chunk_text, chunk_size, chunk_overlap, remaining_separators)
                )
            else:
                chunks.append(chunk_text)

            # Overlap: keep last few splits for context continuity
            overlap_splits = _get_overlap_splits(current_chunk, chunk_overlap, separator)
            current_chunk = overlap_splits + [split]
            current_len = sum(len(s) for s in current_chunk)
        else:
            current_chunk.append(split)
            current_len += split_len + len(separator)

    # Don't forget the last chunk
    if current_chunk:
        chunk_text = separator.join(current_chunk)
        if len(chunk_text) > chunk_size and remaining_separators:
            chunks.extend(
                _recursive_split(chunk_text, chunk_size, chunk_overlap, remaining_separators)
            )
        else:
            chunks.append(chunk_text)

    return [c for c in chunks if c.strip()]


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Last resort: split by raw character count with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks


def _get_overlap_splits(
    splits: List[str], overlap: int, separator: str
) -> List[str]:
    """Return the tail of splits that fits within the overlap budget."""
    overlap_splits = []
    total = 0
    for split in reversed(splits):
        total += len(split) + len(separator)
        if total > overlap:
            break
        overlap_splits.insert(0, split)
    return overlap_splits
