"""
Query router for Stage 3.

Classifies the user's question and dispatches it to the appropriate handler,
each of which uses a different prompt template and retriever configuration.
"""
from __future__ import annotations

import logging
from typing import Dict

from langchain_chroma import Chroma

from src.agent.classifier import classify_intent
from src.retrieval.retriever import get_retriever
from src.generation.llm import format_context, format_citations, run_llm_with_intent

logger = logging.getLogger(__name__)


def _run_handler(intent: str, question: str, vectorstore: Chroma) -> Dict[str, str]:
    """Core handler used by all intent-specific handlers.

    Retrieves relevant chunks, formats context, generates answer, and
    formats citations — all with the prompt appropriate for the intent.

    Args:
        intent:      One of SUMMARIZE, EXPLAIN, COMPARE, ANSWER.
        question:    The user's original question.
        vectorstore: Chroma vectorstore to retrieve from.

    Returns:
        Dict with keys: intent, answer, citations.
    """
    retriever = get_retriever(vectorstore, k=6, search_type="mmr")
    docs = retriever.invoke(question)
    context = format_context(docs)
    answer = run_llm_with_intent(context, question, intent)
    citations = format_citations(docs)

    logger.info("Handler '%s' produced %d-word answer", intent, len(answer.split()))
    return {
        "intent": intent,
        "answer": answer,
        "citations": citations,
    }


def handle_summarize(question: str, vectorstore: Chroma) -> Dict[str, str]:
    """Handle SUMMARIZE intent — returns a structured document summary."""
    return _run_handler("SUMMARIZE", question, vectorstore)


def handle_explain(question: str, vectorstore: Chroma) -> Dict[str, str]:
    """Handle EXPLAIN intent — explains a concept in plain English."""
    return _run_handler("EXPLAIN", question, vectorstore)


def handle_compare(question: str, vectorstore: Chroma) -> Dict[str, str]:
    """Handle COMPARE intent — produces a side-by-side comparison."""
    return _run_handler("COMPARE", question, vectorstore)


def handle_answer(question: str, vectorstore: Chroma) -> Dict[str, str]:
    """Handle ANSWER intent — extracts a specific factual answer."""
    return _run_handler("ANSWER", question, vectorstore)


def route(question: str, vectorstore: Chroma) -> Dict[str, str]:
    """Classify the question and route it to the correct handler.

    Args:
        question:    The user's natural-language question.
        vectorstore: Chroma vectorstore containing ingested documents.

    Returns:
        Dict with keys: intent (str), answer (str), citations (str).
    """
    intent = classify_intent(question)
    logger.info("Routing question to handler: %s", intent)

    handlers = {
        "SUMMARIZE": handle_summarize,
        "EXPLAIN": handle_explain,
        "COMPARE": handle_compare,
        "ANSWER": handle_answer,
    }

    handler = handlers.get(intent, handle_answer)
    return handler(question, vectorstore)
