"""
Tests for Stage 4 — LangGraph workflow.

All LLM and retrieval calls are mocked.
Run with: pytest tests/test_workflow.py -v
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from langchain_core.documents import Document
from src.workflow.graph import (
    ResearchState,
    classify_node,
    generate_node,
    citation_node,
    run_research,
)


def _make_doc(source: str = "paper.pdf", page: int = 0) -> Document:
    return Document(page_content="Sample content.", metadata={"source": source, "page": page})


# ---------------------------------------------------------------------------
# Individual node tests
# ---------------------------------------------------------------------------

def test_classify_node_updates_intent(monkeypatch):
    """classify_node should populate 'intent' in the returned state update."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    with patch("src.workflow.graph.classify_intent", return_value="EXPLAIN"):
        state: ResearchState = {
            "question": "Explain attention",
            "intent": None, "retrieved_docs": None, "context": None,
            "answer": None, "citations": None,
            "needs_more_info": False, "iteration_count": 0,
        }
        result = classify_node(state)
        assert result["intent"] == "EXPLAIN"


def test_generate_node_sets_needs_more_for_short_answer(monkeypatch):
    """generate_node should set needs_more_info=True when answer is < 40 words and iteration < 2."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    short_answer = "Short answer."  # well under 40 words

    with patch("src.workflow.graph.run_llm_with_intent", return_value=short_answer):
        state: ResearchState = {
            "question": "What is X?",
            "intent": "ANSWER",
            "retrieved_docs": [_make_doc()],
            "context": "Some context.",
            "answer": None, "citations": None,
            "needs_more_info": False,
            "iteration_count": 0,
        }
        result = generate_node(state)
        assert result["needs_more_info"] is True
        assert result["iteration_count"] == 1


def test_generate_node_no_loop_when_max_iterations(monkeypatch):
    """generate_node should NOT set needs_more_info when iteration_count >= MAX-1."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    short_answer = "Too short."

    with patch("src.workflow.graph.run_llm_with_intent", return_value=short_answer):
        state: ResearchState = {
            "question": "What?", "intent": "ANSWER",
            "retrieved_docs": [_make_doc()],
            "context": "ctx", "answer": None, "citations": None,
            "needs_more_info": False,
            "iteration_count": 1,  # already at limit
        }
        result = generate_node(state)
        assert result["needs_more_info"] is False


def test_generate_node_no_loop_for_long_answer(monkeypatch):
    """generate_node should NOT loop when answer is sufficiently long."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    long_answer = " ".join(["word"] * 50)  # 50 words — above threshold

    with patch("src.workflow.graph.run_llm_with_intent", return_value=long_answer):
        state: ResearchState = {
            "question": "Explain X?", "intent": "EXPLAIN",
            "retrieved_docs": [_make_doc()],
            "context": "ctx", "answer": None, "citations": None,
            "needs_more_info": False, "iteration_count": 0,
        }
        result = generate_node(state)
        assert result["needs_more_info"] is False


def test_citation_node_formats_citations():
    """citation_node should return a non-empty citations string."""
    state: ResearchState = {
        "question": "Q", "intent": "ANSWER",
        "retrieved_docs": [_make_doc("attention.pdf", 2), _make_doc("attention.pdf", 5)],
        "context": "ctx", "answer": "Some answer.", "citations": None,
        "needs_more_info": False, "iteration_count": 1,
    }
    result = citation_node(state)
    assert "citations" in result
    assert "attention.pdf" in result["citations"]


# ---------------------------------------------------------------------------
# Full graph integration test (mocked)
# ---------------------------------------------------------------------------

def test_run_research_returns_expected_keys(monkeypatch):
    """run_research() should return a dict with intent, answer, and citations."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    mock_vs = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [_make_doc()]
    mock_vs.as_retriever.return_value = mock_retriever

    long_answer = " ".join(["word"] * 60)

    with patch("src.workflow.graph.classify_intent", return_value="ANSWER"), \
         patch("src.workflow.graph.run_llm_with_intent", return_value=long_answer), \
         patch("src.workflow.graph.get_retriever", return_value=mock_retriever):

        result = run_research("What is the model architecture?", mock_vs)

        assert "intent" in result
        assert "answer" in result
        assert "citations" in result
        assert result["intent"] == "ANSWER"
        assert result["answer"] == long_answer
