"""Tests for services.rag: chunking, loading, and ChromaDB round-trip."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from services.rag import chunk_text, index_path, load_documents, search_indexed_content

# ---------------------------------------------------------------------------
# TextChunker
# ---------------------------------------------------------------------------


class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        text = "Hello world"
        assert chunk_text(text, chunk_size=512) == [text]

    def test_exact_chunk_size(self):
        text = "a" * 512
        assert chunk_text(text, chunk_size=512) == [text]

    def test_splits_with_overlap(self):
        text = "a" * 100
        chunks = chunk_text(text, chunk_size=40, overlap=10)
        # Verify overlap: end of chunk N overlaps start of chunk N+1
        assert chunks[0][-10:] == chunks[1][:10]

    def test_covers_entire_text(self):
        text = "abcdefghij" * 20  # 200 chars
        chunks = chunk_text(text, chunk_size=50, overlap=10)
        # Reconstruct: first chunk + non-overlapping parts of the rest
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            reconstructed += chunk[10:]  # skip overlap
        assert text in reconstructed

    def test_empty_text(self):
        assert chunk_text("") == [""]


# ---------------------------------------------------------------------------
# DocumentLoader
# ---------------------------------------------------------------------------


class TestLoadDocuments:
    def test_loads_text_files(self, tmp_path: Path):
        (tmp_path / "hello.py").write_text("print('hi')")
        (tmp_path / "readme.md").write_text("# Readme")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 2
        extensions = {meta["extension"] for _, meta in docs}
        assert extensions == {".py", ".md"}

    def test_binary_files_indexed_as_metadata_only(self, tmp_path: Path):
        (tmp_path / "image.png").write_bytes(b"\x89PNG\x00\x01\x02")
        (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 2
        for text, meta in docs:
            assert text.startswith("[binary file:")
            assert meta["binary"] == "true"

    def test_skips_empty_files(self, tmp_path: Path):
        (tmp_path / "empty.txt").write_text("")
        (tmp_path / "whitespace.txt").write_text("   \n  ")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 0

    def test_recurses_subdirectories(self, tmp_path: Path):
        sub = tmp_path / "sub" / "deep"
        sub.mkdir(parents=True)
        (sub / "nested.py").write_text("x = 1")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert "nested.py" in docs[0][1]["relative"]

    def test_metadata_contains_source_and_relative(self, tmp_path: Path):
        (tmp_path / "code.js").write_text("const x = 1;")
        docs = load_documents(str(tmp_path))
        meta = docs[0][1]
        assert "source" in meta
        assert meta["relative"] == "code.js"
        assert meta["extension"] == ".js"

    def test_skips_ignored_folders(self, tmp_path: Path):
        for folder in ("node_modules", "build", "__pycache__", ".git"):
            d = tmp_path / folder
            d.mkdir()
            (d / "file.py").write_text("x = 1")
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "real.py").write_text("y = 2")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0][1]["relative"] == "src/real.py"


# ---------------------------------------------------------------------------
# ChromaDB round-trip (scan + search)
# ---------------------------------------------------------------------------


class TestChromaRoundTrip:
    def test_scan_and_search(self, tmp_path: Path, monkeypatch):
        # Use a temp dir for ChromaDB storage
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()
        monkeypatch.setattr("services.rag.CHROMA_PERSIST_DIR", str(chroma_dir))

        # Create sample docs
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "python.md").write_text(
            "Python is a high-level programming language known for its readability."
        )
        (docs_dir / "rust.md").write_text(
            "Rust is a systems programming language focused on safety and performance."
        )

        # Scan
        result = index_path(str(docs_dir))
        assert "2 file(s)" in result
        assert "chunk(s) indexed" in result

        # Search
        results = search_indexed_content("high-level readable language", str(docs_dir))
        assert "python.md" in results.lower() or "Python" in results

    def test_index_invalid_path(self):
        result = index_path("/nonexistent/path/12345")
        assert "Error" in result

    def test_index_empty_folder(self, tmp_path: Path, monkeypatch):
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()
        monkeypatch.setattr("services.rag.CHROMA_PERSIST_DIR", str(chroma_dir))

        empty = tmp_path / "empty"
        empty.mkdir()
        result = index_path(str(empty))
        assert "No supported content" in result

    def test_search_without_scan(self, tmp_path: Path, monkeypatch):
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()
        monkeypatch.setattr("services.rag.CHROMA_PERSIST_DIR", str(chroma_dir))

        result = search_indexed_content("anything")
        assert "No indexed content" in result

    def test_index_single_file_and_search(self, tmp_path: Path, monkeypatch):
        chroma_dir = tmp_path / "chroma"
        chroma_dir.mkdir()
        monkeypatch.setattr("services.rag.CHROMA_PERSIST_DIR", str(chroma_dir))

        doc_path = tmp_path / "python.md"
        doc_path.write_text("Python emphasizes readability and developer productivity.")

        result = index_path(str(doc_path))
        assert "1 file(s)" in result

        results = search_indexed_content("developer productivity", str(doc_path))
        assert "python.md" in results.lower() or "Python" in results
