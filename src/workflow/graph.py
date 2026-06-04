"""
LangGraph workflow for Stage 4.

Implements a stateful multi-step research pipeline:
  classify → retrieve → generate → [loop if short] → citations → END

The conditional loop fires if the generated answer is too short and the
iteration count is below the maximum (2), triggering a second retrieval pass.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

from src.agent.classifier import classify_intent
from src.retrieval.retriever import get_retriever
from src.generation.llm import format_context, format_citations, run_llm_with_intent

load_dotenv()

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 2
MIN_ANSWER_WORDS = 40

# Cache of compiled graphs keyed by vectorstore id().
# Avoids re-running LangGraph's compile step (graph validation + wiring) on
# every request, which otherwise adds latency proportional to graph size.
_compiled_graph_cache: dict[int, Any] = {}


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    """Shared state passed between all nodes in the graph."""
    question: str
    intent: Optional[str]
    retrieved_docs: Optional[list]
    context: Optional[str]
    answer: Optional[str]
    citations: Optional[str]
    needs_more_info: bool
    iteration_count: int


# ---------------------------------------------------------------------------
# Node functions — each takes ResearchState, returns a partial update dict
# ---------------------------------------------------------------------------

def classify_node(state: ResearchState) -> dict:
    """Node 1: classify the user's question into an intent.

    Args:
        state: Current graph state with 'question' populated.

    Returns:
        Partial state update with 'intent'.
    """
    intent = classify_intent(state["question"])
    logger.info("[Graph] classify_node → intent=%s", intent)
    return {"intent": intent}


def _make_retrieve_node(vectorstore: Chroma):
    """Factory that returns a retrieve_node bound to the given vectorstore."""

    def retrieve_node(state: ResearchState) -> dict:
        """Node 2: retrieve relevant chunks via MMR search.

        Args:
            state: Current graph state with 'question' and 'iteration_count'.

        Returns:
            Partial state update with 'retrieved_docs' and 'context'.
        """
        iteration = state["iteration_count"]
        # On second pass, fetch more candidates to broaden coverage
        k = 6 if iteration == 0 else 8
        retriever = get_retriever(vectorstore, k=k, search_type="mmr")
        docs = retriever.invoke(state["question"])
        context = format_context(docs)
        logger.info("[Graph] retrieve_node → fetched %d docs (pass %d)", len(docs), iteration + 1)
        return {"retrieved_docs": docs, "context": context}

    return retrieve_node


def generate_node(state: ResearchState) -> dict:
    """Node 3: generate an answer using the intent-matched prompt.

    Sets 'needs_more_info' to True if the answer is too short and we
    haven't hit the iteration limit — this triggers a second retrieval pass.

    Args:
        state: Current graph state with 'context', 'question', 'intent'.

    Returns:
        Partial state update with 'answer', 'needs_more_info', 'iteration_count'.
    """
    answer = run_llm_with_intent(
        state["context"],
        state["question"],
        state["intent"],
    )
    iteration = state["iteration_count"]
    word_count = len(answer.split())
    needs_more = word_count < MIN_ANSWER_WORDS and iteration < MAX_ITERATIONS - 1

    logger.info(
        "[Graph] generate_node → %d words, needs_more=%s, iteration=%d",
        word_count, needs_more, iteration,
    )
    return {
        "answer": answer,
        "needs_more_info": needs_more,
        "iteration_count": iteration + 1,
    }


def citation_node(state: ResearchState) -> dict:
    """Node 4: format citations from the retrieved documents.

    Args:
        state: Current graph state with 'retrieved_docs'.

    Returns:
        Partial state update with 'citations'.
    """
    docs = state["retrieved_docs"] or []
    citations = format_citations(docs)
    # splitlines() returns [] for empty strings, so count is always correct.
    citation_count = len(citations.splitlines()) if citations else 0
    logger.info("[Graph] citation_node → formatted %d unique citations", citation_count)
    return {"citations": citations}


def _should_loop(state: ResearchState) -> str:
    """Conditional edge: decide whether to loop back for more retrieval.

    Args:
        state: Current graph state after generate_node runs.

    Returns:
        "retrieve" to loop, "citations" to proceed to final output.
    """
    if state["needs_more_info"]:
        logger.info("[Graph] Answer insufficient — triggering second retrieval pass")
        return "retrieve"
    return "citations"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph(vectorstore: Chroma) -> StateGraph:
    """Assemble and compile the LangGraph research workflow.

    Flow:
        classify → retrieve → generate → (loop?) → citations → END

    Args:
        vectorstore: Chroma vectorstore to retrieve documents from.

    Returns:
        A compiled LangGraph StateGraph ready for invocation.
    """
    retrieve_node = _make_retrieve_node(vectorstore)

    graph = StateGraph(ResearchState)

    graph.add_node("classify", classify_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("citations", citation_node)

    graph.set_entry_point("classify")
    graph.add_edge("classify", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_conditional_edges("generate", _should_loop)
    graph.add_edge("citations", END)

    return graph.compile()


def run_research(question: str, vectorstore: Chroma) -> dict:
    """Run the full LangGraph research workflow on a single question.

    The compiled graph is cached by vectorstore identity so that LangGraph's
    compile step (graph wiring + validation) only runs once per vectorstore
    rather than on every question.

    Args:
        question:    The user's natural-language question.
        vectorstore: Chroma vectorstore containing ingested documents.

    Returns:
        Dict with keys: intent (str), answer (str), citations (str).
    """
    vs_id = id(vectorstore)
    if vs_id not in _compiled_graph_cache:
        _compiled_graph_cache[vs_id] = build_graph(vectorstore)
    compiled = _compiled_graph_cache[vs_id]

    initial_state: ResearchState = {
        "question": question,
        "intent": None,
        "retrieved_docs": None,
        "context": None,
        "answer": None,
        "citations": None,
        "needs_more_info": False,
        "iteration_count": 0,
    }

    final_state = compiled.invoke(initial_state)
    return {
        "intent": final_state["intent"],
        "answer": final_state["answer"],
        "citations": final_state["citations"],
    }


def invalidate_graph_cache() -> None:
    """Clear the compiled graph cache.

    Call this after replacing the vectorstore (e.g. after a new PDF upload)
    so the next run_research() call compiles a fresh graph bound to the new store.
    """
    _compiled_graph_cache.clear()
    logger.info("[Graph] Compiled graph cache cleared.")
