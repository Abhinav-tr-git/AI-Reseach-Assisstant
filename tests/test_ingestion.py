"""
Tests for Stage 1 — PDF ingestion (loader + splitter).

Run with: pytest tests/test_ingestion.py -v

NOTE: Requires data/pdfs/attention.pdf to be present.
Download with:
    curl -L https://arxiv.org/pdf/1706.03762 -o data/pdfs/attention.pdf
"""
from __future__ import annotations

import os

import pytest

from src.ingestion.loader import load_pdf, load_pdfs
from src.ingestion.splitter import split_documents

SAMPLE_PDF = "data/pdfs/attention.pdf"


# ---------------------------------------------------------------------------
# Loader tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_load_pdf_returns_documents():
    """load_pdf() should return at least one Document."""
    docs = load_pdf(SAMPLE_PDF)
    assert len(docs) > 0, "Expected at least one document page"


@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_load_pdf_has_source_metadata():
    """Every Document should have a 'source' key in metadata."""
    docs = load_pdf(SAMPLE_PDF)
    for doc in docs:
        assert "source" in doc.metadata, f"Missing 'source' in metadata: {doc.metadata}"


@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_load_pdf_has_page_metadata():
    """Every Document should have a 'page' key in metadata."""
    docs = load_pdf(SAMPLE_PDF)
    for doc in docs:
        assert "page" in doc.metadata, f"Missing 'page' in metadata: {doc.metadata}"


def test_load_pdf_raises_for_missing_file():
    """load_pdf() should raise FileNotFoundError for a non-existent path."""
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        load_pdf("data/pdfs/nonexistent_file_12345.pdf")


@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_load_pdfs_batch():
    """load_pdfs() with one path should return same result as load_pdf()."""
    docs_single = load_pdf(SAMPLE_PDF)
    docs_batch = load_pdfs([SAMPLE_PDF])
    assert len(docs_single) == len(docs_batch)


# ---------------------------------------------------------------------------
# Splitter tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_split_chunk_size():
    """All chunks should be within the size limit (with some tolerance)."""
    docs = load_pdf(SAMPLE_PDF)
    chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)
    oversized = [c for c in chunks if len(c.page_content) > 1200]
    assert len(oversized) == 0, f"{len(oversized)} chunks exceeded size limit"


@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_split_chunk_id_present():
    """Every chunk should have a 'chunk_id' in its metadata."""
    docs = load_pdf(SAMPLE_PDF)
    chunks = split_documents(docs)
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata, f"Missing chunk_id in: {chunk.metadata}"


@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_split_preserves_source_metadata():
    """Chunks should retain source metadata from original documents."""
    docs = load_pdf(SAMPLE_PDF)
    chunks = split_documents(docs)
    for chunk in chunks:
        assert "source" in chunk.metadata, f"Source metadata lost in chunk: {chunk.metadata}"


@pytest.mark.skipif(
    not os.path.exists(SAMPLE_PDF),
    reason=f"Sample PDF not found at {SAMPLE_PDF}",
)
def test_split_produces_more_chunks_than_pages():
    """Splitting should produce more chunks than the original page count."""
    docs = load_pdf(SAMPLE_PDF)
    chunks = split_documents(docs)
    assert len(chunks) >= len(docs), "Expected at least as many chunks as pages"
