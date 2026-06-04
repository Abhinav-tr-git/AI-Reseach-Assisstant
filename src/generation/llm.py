"""
LLM chain utilities, citation formatter, and context formatter.

Stage 1: build_qa_chain / ask — LCEL-based QA chain (replaces deprecated RetrievalQA)
Stage 2+: format_citations, format_context, run_llm_with_intent — used by router & graph
"""
from __future__ import annotations

import logging
import os
from typing import List

import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.generation.prompts import QA_PROMPT, INTENT_PROMPT_MAP

load_dotenv()

logger = logging.getLogger(__name__)

LLM_MODEL = "gpt-oss-120b"  # Single source of truth — import this in classifier.py
_llm_cache: dict[float, ChatOpenAI] = {}


def _get_llm(temperature: float = 0) -> ChatOpenAI:
    """Return a cached ChatOpenAI instance, creating it only once per temperature.

    Caching avoids recreating the underlying httpx connection pool on every
    LLM call, which wastes ~5ms and defeats HTTP keep-alive.

    Args:
        temperature: Sampling temperature. 0 = deterministic.

    Returns:
        Configured ChatOpenAI instance.

    Raises:
        ValueError: If OPENAI_API_KEY is not set.
    """
    if temperature not in _llm_cache:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_API_BASE", None)
        
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment. Check your .env file.")
        
        # If using OpenRouter key but no base URL is set, default to OpenRouter
        if api_key.startswith("sk-or") and not base_url:
            base_url = "https://openrouter.ai/api/v1"
            
        _llm_cache[temperature] = ChatOpenAI(
            model=LLM_MODEL, 
            temperature=temperature, 
            api_key=api_key,
            base_url=base_url
        )
    return _llm_cache[temperature]


# ---------------------------------------------------------------------------
# Stage 1 — LCEL-based QA chain (replaces deprecated RetrievalQA)
# ---------------------------------------------------------------------------

class _QAChain:
    """Minimal QA chain using LCEL primitives.

    Replaces the deprecated ``RetrievalQA.from_chain_type`` pattern that was
    removed in LangChain 0.3+.  The public interface (``invoke`` accepting
    ``{"query": ...}`` and returning ``{"result": ..., "source_documents": ...}``)
    is identical so ``ask()`` and ``main_stage1.py`` need no changes.
    """

    def __init__(self, retriever, llm):
        self._retriever = retriever
        self._llm = llm

    def invoke(self, inputs: dict) -> dict:
        question = inputs["query"]
        docs = self._retriever.invoke(question)
        context = format_context(docs)
        prompt_text = QA_PROMPT.format(context=context, question=question)
        response = self._llm.invoke(prompt_text)
        return {"result": response.content, "source_documents": docs}


def build_qa_chain(vectorstore: Chroma) -> _QAChain:
    """Build a basic QA chain (Stage 1).

    Retrieves top-4 chunks via similarity search, concatenates them into
    context, and feeds to the configured LLM.

    Args:
        vectorstore: A Chroma vectorstore instance.

    Returns:
        A ``_QAChain`` instance with the same ``.invoke()`` API as the
        old ``RetrievalQA`` chain.
    """
    llm = _get_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return _QAChain(retriever, llm)


# ---------------------------------------------------------------------------
# Shared page-number helper
# ---------------------------------------------------------------------------

def _display_page(page: "int | str") -> "int | str":
    """Convert a 0-based page index to a 1-based display number.

    ChromaDB stores page numbers as 0-based integers. This helper makes
    the conversion explicit and avoids copy-pasting across format functions.
    """
    return page + 1 if isinstance(page, int) else page


def ask(chain: _QAChain, question: str) -> dict:
    """Run a question through the basic QA chain.

    Args:
        chain:    A ``_QAChain`` instance returned by ``build_qa_chain``.
        question: The user's natural-language question.

    Returns:
        Dict with keys:
            "answer"  — str: the generated answer
            "sources" — list[Document]: source documents used
    """
    try:
        result = chain.invoke({"query": question})
        return {
            "answer": result["result"],
            "sources": result["source_documents"],
        }
    except openai.APIError as e:
        logger.error("OpenAI API error: %s", e)
        return {
            "answer": "Sorry, there was an error contacting the AI service. Please try again.",
            "sources": [],
        }


# ---------------------------------------------------------------------------
# Stage 2+ — Context and citation formatters
# ---------------------------------------------------------------------------

def format_context(source_docs: List[Document]) -> str:
    """Combine retrieved chunks into a labelled context string.

    Each chunk is prefixed with its source file and page number so the LLM
    can reference specific locations.

    Args:
        source_docs: List of Document objects from retrieval.

    Returns:
        A single formatted string with all excerpts labelled.
    """
    parts = []
    for i, doc in enumerate(source_docs, 1):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page_display = _display_page(doc.metadata.get("page", "?"))
        parts.append(
            f"--- Excerpt {i} (from {source}, page {page_display}) ---\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n".join(parts)


def format_citations(source_docs: List[Document]) -> str:
    """Format source documents into a deduplicated citation block.

    Example output:
        [1] attention.pdf — Page 3
        [2] attention.pdf — Page 7

    Args:
        source_docs: List of Document objects from retrieval.

    Returns:
        A newline-separated string of citation references.
    """
    seen: set = set()
    citations: List[str] = []
    idx = 1
    for doc in source_docs:
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page_display = _display_page(doc.metadata.get("page", "?"))
        key = f"{source}-{page_display}"
        if key not in seen:
            seen.add(key)
            citations.append(f"[{idx}] {source} — Page {page_display}")
            idx += 1
    return "\n".join(citations)


def run_llm_with_intent(context: str, question: str, intent: str) -> str:
    """Generate an answer using the prompt template matched to the intent.

    Args:
        context:  Pre-formatted context string (output of format_context).
        question: The user's original question.
        intent:   One of SUMMARIZE, EXPLAIN, COMPARE, ANSWER.

    Returns:
        The LLM-generated answer string.
    """
    prompt_template = INTENT_PROMPT_MAP.get(intent, INTENT_PROMPT_MAP["ANSWER"])
    llm = _get_llm()

    try:
        prompt = prompt_template.format(context=context, question=question)
        response = llm.invoke(prompt)
        return response.content
    except openai.APIError as e:
        logger.error("OpenAI API error during generation: %s", e)
        return "Sorry, there was an error generating the answer. Please try again."
