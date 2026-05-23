"""
document_loader.py
------------------
Loads documents from a directory. Supports PDF, TXT, and Markdown.
Each loaded document is returned as a dict with 'text' and 'metadata'.
"""

import os
from pathlib import Path
from typing import List, Dict, Any
from loguru import logger


def load_documents(docs_dir: str) -> List[Dict[str, Any]]:
    """
    Recursively load all supported documents from a directory.

    Returns a list of dicts:
        {
            "text": "full document text...",
            "metadata": {
                "source": "filename.pdf",
                "file_path": "/abs/path/to/file",
                "file_type": "pdf",
                "total_pages": 5,   # PDFs only
            }
        }
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Directory not found: {docs_dir}")

    documents = []
    supported = {".pdf", ".txt", ".md", ".markdown"}

    all_files = [f for f in docs_path.rglob("*") if f.suffix.lower() in supported]
    logger.info(f"Found {len(all_files)} documents in {docs_dir}")

    for file_path in all_files:
        try:
            doc = _load_single_file(file_path)
            if doc and doc["text"].strip():
                documents.append(doc)
                logger.debug(f"Loaded: {file_path.name} ({len(doc['text'])} chars)")
            else:
                logger.warning(f"Skipped empty file: {file_path.name}")
        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {e}")

    logger.info(f"Successfully loaded {len(documents)} documents")
    return documents


def _load_single_file(file_path: Path) -> Dict[str, Any]:
    """Dispatch to the correct loader based on file extension."""
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        return _load_pdf(file_path)
    elif ext in {".txt", ".md", ".markdown"}:
        return _load_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _load_pdf(file_path: Path) -> Dict[str, Any]:
    """Load a PDF file, extracting text page by page."""
    try:
        import pypdf
    except ImportError:
        raise ImportError("pypdf not installed. Run: pip install pypdf")

    text_parts = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        total_pages = len(reader.pages)
        for page_num, page in enumerate(reader.pages, 1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                # Tag each page so citations can reference page numbers
                text_parts.append(f"[Page {page_num}]\n{page_text}")

    return {
        "text": "\n\n".join(text_parts),
        "metadata": {
            "source": file_path.name,
            "file_path": str(file_path.resolve()),
            "file_type": "pdf",
            "total_pages": total_pages,
        },
    }


def _load_text(file_path: Path) -> Dict[str, Any]:
    """Load a plain text or Markdown file."""
    encodings = ["utf-8", "utf-8-sig", "latin-1"]
    text = None

    for encoding in encodings:
        try:
            text = file_path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise UnicodeDecodeError(f"Could not decode {file_path.name}")

    return {
        "text": text,
        "metadata": {
            "source": file_path.name,
            "file_path": str(file_path.resolve()),
            "file_type": file_path.suffix.lstrip("."),
        },
    }
