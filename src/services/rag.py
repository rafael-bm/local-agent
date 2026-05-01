"""Path-based RAG: index files or folders into ChromaDB and query them."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")

SUPPORTED_TEXT_EXTENSIONS: set[str] = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".c", ".cpp",
    ".h", ".rb", ".sh", ".yml", ".yaml", ".json", ".toml", ".md", ".txt",
    ".rst", ".html", ".css", ".csv", ".xml", ".sql", ".dockerfile", ".env",
    ".cfg", ".ini", ".conf",
}

SUPPORTED_PDF_EXTENSIONS: set[str] = {".pdf"}

SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS

IGNORE_FOLDERS: set[str] = {
    "__pycache__", ".venv", "venv", "env", ".env",
    "node_modules", ".next", ".nuxt",
    "build", "out", "dist", "target", "bin", "obj",
    ".git", ".svn", ".hg",
    ".idea", ".vscode", ".eclipse",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "coverage", ".coverage", "htmlcov",
    ".eggs", "*.egg-info",
    ".gradle", ".mvn",
    "vendor",
    "chroma_data",
}

CHUNK_SIZE = 512  # characters
CHUNK_OVERLAP = 50


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def _is_binary(path: Path) -> bool:
    """Return True if *path* appears to be a binary file (null bytes in first 8KB)."""
    try:
        chunk = path.read_bytes()[:8192]
        return b"\x00" in chunk
    except OSError:
        return True


def _read_text_file(path: Path) -> str:
    """Read a text file, returning empty string on decode errors."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _read_pdf_file(path: Path) -> str:
    """Extract text from a PDF using PyMuPDF."""
    try:
        import pymupdf
        doc = pymupdf.open(str(path))
        pages = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(pages)
    except Exception:
        return ""


def _load_document(path: Path, root: Path) -> tuple[str, dict] | None:
    """Load one file into ``(text, metadata)`` form."""
    suffix = path.suffix.lower()
    meta = {
        "source": str(path),
        "relative": str(path.relative_to(root)),
        "extension": suffix,
    }

    if suffix not in SUPPORTED_EXTENSIONS or _is_binary(path):
        return (
            f"[binary file: {path.relative_to(root)}]",
            {**meta, "binary": "true"},
        )

    if suffix in SUPPORTED_PDF_EXTENSIONS:
        text = _read_pdf_file(path)
    else:
        text = _read_text_file(path)

    if not text.strip():
        return None

    return text, meta


def load_documents(path_str: str) -> list[tuple[str, dict]]:
    """Load one file or recursively walk one directory into ``(text, metadata)`` pairs."""
    docs: list[tuple[str, dict]] = []
    target_path = Path(path_str).resolve()

    if target_path.is_file():
        root = target_path.parent
        loaded = _load_document(target_path, root)
        if loaded is not None:
            docs.append(loaded)
        return docs

    root = target_path
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORE_FOLDERS for part in path.relative_to(root).parts):
            continue
        loaded = _load_document(path, root)
        if loaded is not None:
            docs.append(loaded)

    return docs


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_text(
        text: str,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split *text* into overlapping chunks of roughly *chunk_size* chars."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


# ---------------------------------------------------------------------------
# ChromaDB store
# ---------------------------------------------------------------------------

def _collection_name(path_str: str) -> str:
    """Deterministic collection name from a file or folder path."""
    digest = hashlib.sha256(
        str(Path(path_str).resolve()).encode()
    ).hexdigest()[:16]
    return f"rag_{digest}"


def _get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def index_path(path_str: str) -> str:
    """Index one file or one folder into ChromaDB.

    Returns a human-readable summary of what was ingested.
    """
    target_path = Path(path_str)
    if not target_path.exists():
        return f"Error: '{path_str}' does not exist."
    if not target_path.is_file() and not target_path.is_dir():
        return f"Error: '{path_str}' is not a valid file or directory."

    docs = load_documents(path_str)
    if not docs:
        return f"No supported content found in '{path_str}'."

    client = _get_client()
    collection = client.get_or_create_collection(
        name=_collection_name(path_str),
        embedding_function=DefaultEmbeddingFunction(),
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for text, meta in docs:
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            doc_id = hashlib.sha256(
                f"{meta['source']}::chunk_{i}".encode()
            ).hexdigest()
            ids.append(doc_id)
            documents.append(chunk)
            metadatas.append({**meta, "chunk_index": str(i)})

    # Upsert in batches to avoid hitting API limits
    batch_size = 500
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return (
        f"Indexed '{path_str}': {len(docs)} file(s), "
        f"{len(ids)} chunk(s) indexed into collection '{collection.name}'."
    )


def search_indexed_content(
    query: str,
    indexed_path: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """Search indexed content for chunks relevant to *query*.

    If *indexed_path* is given, search only that file or folder collection;
    otherwise search all collections.
    """
    client = _get_client()

    if indexed_path:
        col_name = _collection_name(indexed_path)
        try:
            collection = client.get_collection(
                name=col_name,
                embedding_function=DefaultEmbeddingFunction(),
            )
        except Exception:
            return f"No indexed data found for '{indexed_path}'. Run index_path first."
        collections = [collection]
    else:
        collections = [
            client.get_collection(
                name=c.name,
                embedding_function=DefaultEmbeddingFunction(),
            )
            for c in client.list_collections()
            if c.name.startswith("rag_")
        ]

    if not collections:
        return "No indexed content found. Use index_path first."

    all_results: list[tuple[float, str, dict]] = []

    for col in collections:
        if col.count() == 0:
            continue
        results = col.query(query_texts=[query], n_results=min(top_k, col.count()))
        for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
        ):
            all_results.append((dist, doc, meta))

    if not all_results:
        return "No relevant results found."

    # Sort by distance (lower = more similar) and take top_k
    all_results.sort(key=lambda x: x[0])
    all_results = all_results[:top_k]

    parts: list[str] = []
    for i, (dist, doc, meta) in enumerate(all_results, 1):
        source = meta.get("relative", meta.get("source", "unknown"))
        parts.append(f"--- Result {i} (from {source}) ---\n{doc}")

    return "\n\n".join(parts)
