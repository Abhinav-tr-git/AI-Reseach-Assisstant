"""
Tests for Stage 1/2 — retrieval (embedder + retriever).

These tests mock OpenAI calls so they don't require a live API key.
Run with: pytest tests/test_retrieval.py -v
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import src.retrieval.embedder as embedder_module
from src.retrieval.retriever import get_retriever


# ---------------------------------------------------------------------------
# Embedder tests (mocked)
# ---------------------------------------------------------------------------

def test_build_vectorstore_requires_api_key(monkeypatch):
    """build_vectorstore should raise ValueError if OPENAI_API_KEY is missing."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY not found"):
        embedder_module._get_embeddings()


def test_load_vectorstore_raises_if_missing(tmp_path, monkeypatch):
    """load_vectorstore should raise FileNotFoundError if no store exists.

    Bug 1 fix: CHROMA_DIR is now read inside _get_chroma_dir() at call-time,
    so monkeypatch works without the fragile importlib.reload() workaround.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "nonexistent"))

    # No importlib.reload() needed — _get_chroma_dir() reads env at call time.
    with pytest.raises(FileNotFoundError, match="No ChromaDB store found"):
        embedder_module.load_vectorstore()


# ---------------------------------------------------------------------------
# Retriever tests (mocked vectorstore)
# ---------------------------------------------------------------------------

def test_get_retriever_mmr():
    """get_retriever should return a retriever configured for MMR search."""
    mock_vs = MagicMock()
    mock_retriever = MagicMock()
    mock_vs.as_retriever.return_value = mock_retriever

    result = get_retriever(mock_vs, k=6, search_type="mmr")

    mock_vs.as_retriever.assert_called_once()
    call_kwargs = mock_vs.as_retriever.call_args.kwargs
    assert call_kwargs["search_type"] == "mmr"
    assert call_kwargs["search_kwargs"]["k"] == 6
    assert call_kwargs["search_kwargs"]["fetch_k"] == 20
    assert result == mock_retriever


def test_get_retriever_similarity():
    """get_retriever with search_type='similarity' should not include fetch_k."""
    mock_vs = MagicMock()
    get_retriever(mock_vs, k=4, search_type="similarity")

    call_kwargs = mock_vs.as_retriever.call_args.kwargs
    assert call_kwargs["search_type"] == "similarity"
    assert "fetch_k" not in call_kwargs["search_kwargs"]


def test_get_retriever_default_k():
    """get_retriever default k should be 6."""
    mock_vs = MagicMock()
    get_retriever(mock_vs)

    call_kwargs = mock_vs.as_retriever.call_args.kwargs
    assert call_kwargs["search_kwargs"]["k"] == 6
