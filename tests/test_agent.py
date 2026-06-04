"""
Tests for Stage 3 — routing agent (classifier + router).

All OpenAI calls are mocked so no API key is required.
Run with: pytest tests/test_agent.py -v
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch, patch as mock_patch

import pytest

# Import modules at the top level so patch.object always targets the
# already-cached module — importing inside a `with patch()` block is
# unreliable because the module may already be in sys.modules.
import src.agent.classifier as classifier_module
import src.agent.router as router_module


# ---------------------------------------------------------------------------
# Classifier tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("llm_response,expected_intent", [
    ("SUMMARIZE", "SUMMARIZE"),
    ("EXPLAIN", "EXPLAIN"),
    ("COMPARE", "COMPARE"),
    ("ANSWER", "ANSWER"),
    ("summarize", "SUMMARIZE"),          # lowercase normalised
    ("UNKNOWN_LABEL", "ANSWER"),         # invalid → fallback ANSWER
    ("  EXPLAIN  ", "EXPLAIN"),          # whitespace stripped
])
def test_classify_intent_variants(llm_response: str, expected_intent: str, monkeypatch):
    """classify_intent should normalise responses and fall back to ANSWER for unknowns."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    mock_llm_instance = MagicMock()
    mock_llm_instance.invoke.return_value = MagicMock(content=llm_response)

    # patch.object targets the module already in sys.modules — always reliable.
    with patch.object(classifier_module, "_get_llm", return_value=mock_llm_instance):
        result = classifier_module.classify_intent("What is this paper about?")
        assert result == expected_intent


def test_classify_intent_raises_without_api_key(monkeypatch):
    """classify_intent should raise ValueError if OPENAI_API_KEY is missing."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # _get_llm() (called inside classify_intent) validates the key and raises.
    with pytest.raises(ValueError, match="OPENAI_API_KEY not found"):
        classifier_module.classify_intent("test question")


# ---------------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------------

def test_route_dispatches_to_correct_handler(monkeypatch):
    """route() should call the handler matching the classified intent."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    mock_vs = MagicMock()
    mock_result = {"intent": "SUMMARIZE", "answer": "A summary.", "citations": "[1] doc.pdf — Page 1"}

    with patch.object(router_module, "classify_intent", return_value="SUMMARIZE"), \
         patch.object(router_module, "handle_summarize", return_value=mock_result) as mock_handler:

        result = router_module.route("Summarise this paper", mock_vs)

        mock_handler.assert_called_once_with("Summarise this paper", mock_vs)
        assert result["intent"] == "SUMMARIZE"


def test_route_defaults_to_answer_for_unknown_intent(monkeypatch):
    """route() should call handle_answer when intent doesn't match a known key."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    mock_vs = MagicMock()

    with patch.object(router_module, "classify_intent", return_value="BOGUS"), \
         patch.object(router_module, "handle_answer", return_value={
             "intent": "BOGUS", "answer": "Fallback answer", "citations": ""
         }) as mock_handler:

        router_module.route("Random question", mock_vs)
        mock_handler.assert_called_once()


@pytest.mark.parametrize("intent,handler_name", [
    ("SUMMARIZE", "handle_summarize"),
    ("EXPLAIN",   "handle_explain"),
    ("COMPARE",   "handle_compare"),
    ("ANSWER",    "handle_answer"),
])
def test_all_intents_route_to_correct_handler(intent, handler_name, monkeypatch):
    """Each intent should dispatch to the corresponding named handler."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    mock_vs = MagicMock()

    mock_result = {"intent": intent, "answer": "Test answer", "citations": ""}

    with patch.object(router_module, "classify_intent", return_value=intent), \
         patch.object(router_module, handler_name, return_value=mock_result) as mock_handler:

        result = router_module.route("Test question", mock_vs)
        mock_handler.assert_called_once()
        assert result["intent"] == intent
