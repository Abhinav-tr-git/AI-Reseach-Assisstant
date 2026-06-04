"""
Tests for Stage 1/2 — generation (LLM utilities).

Mocks all OpenAI calls. Tests citation formatting, context formatting,
and the QA chain interface.
Run with: pytest tests/test_generation.py -v
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from langchain_core.documents import Document
from src.generation.llm import format_citations, format_context
import src.generation.llm as llm_module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(source: str, page: int, content: str = "Some text.") -> Document:
    return Document(page_content=content, metadata={"source": source, "page": page})


# ---------------------------------------------------------------------------
# format_citations tests
# ---------------------------------------------------------------------------

def test_format_citations_basic():
    """Citations should list source file and page number."""
    docs = [_make_doc("/data/pdfs/paper.pdf", 2)]
    result = format_citations(docs)
    assert "paper.pdf" in result
    assert "Page 3" in result   # page is 0-indexed, display is +1
    assert "[1]" in result


def test_format_citations_deduplication():
    """Duplicate source+page pairs should appear only once."""
    docs = [
        _make_doc("/data/pdfs/a.pdf", 1),
        _make_doc("/data/pdfs/a.pdf", 1),  # duplicate
        _make_doc("/data/pdfs/a.pdf", 3),
    ]
    result = format_citations(docs)
    lines = [l for l in result.strip().split("\n") if l]
    assert len(lines) == 2, f"Expected 2 unique citations, got {len(lines)}"


def test_format_citations_multiple_sources():
    """Citations from multiple files should all appear."""
    docs = [
        _make_doc("/data/pdfs/a.pdf", 0),
        _make_doc("/data/pdfs/b.pdf", 5),
    ]
    result = format_citations(docs)
    assert "a.pdf" in result
    assert "b.pdf" in result


def test_format_citations_empty():
    """Empty source_docs should return an empty string."""
    result = format_citations([])
    assert result == ""


# ---------------------------------------------------------------------------
# format_context tests
# ---------------------------------------------------------------------------

def test_format_context_includes_excerpt_label():
    """Context should include 'Excerpt N' label for each chunk."""
    docs = [_make_doc("/data/pdfs/paper.pdf", 0, "The sky is blue.")]
    result = format_context(docs)
    assert "Excerpt 1" in result
    assert "The sky is blue." in result


def test_format_context_includes_source_and_page():
    """Context labels should include the source file and page number."""
    docs = [_make_doc("/data/pdfs/attention.pdf", 4, "Attention is all you need.")]
    result = format_context(docs)
    assert "attention.pdf" in result
    assert "page 5" in result.lower()


def test_format_context_multiple_chunks():
    """Multiple chunks should all appear, separated."""
    docs = [
        _make_doc("/data/pdfs/a.pdf", 0, "First chunk."),
        _make_doc("/data/pdfs/a.pdf", 1, "Second chunk."),
    ]
    result = format_context(docs)
    assert "First chunk." in result
    assert "Second chunk." in result
    assert "Excerpt 1" in result
    assert "Excerpt 2" in result


# ---------------------------------------------------------------------------
# LLM API key validation
# ---------------------------------------------------------------------------

def test_get_llm_raises_without_api_key(monkeypatch):
    """_get_llm() should raise ValueError if OPENAI_API_KEY is not set."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # Clear the cache so the missing key is evaluated on this call.
    llm_module._llm_cache.clear()
    with pytest.raises(ValueError, match="OPENAI_API_KEY not found"):
        llm_module._get_llm()
