"""
Retriever configuration.

Wraps the ChromaDB vectorstore with MMR (Maximal Marginal Relevance) search
to return diverse, high-relevance chunks.
"""
from __future__ import annotations

import logging

from langchain_chroma import Chroma
from langchain_core.retrievers import BaseRetriever

logger = logging.getLogger(__name__)


def get_retriever(
    vectorstore: Chroma,
    k: int = 6,
    search_type: str = "mmr",
    fetch_k: int = 20,
) -> BaseRetriever:
    """Return a configured retriever for the given vectorstore.

    Uses MMR by default to balance relevance with diversity — avoids returning
    near-duplicate chunks from the same page.

    Args:
        vectorstore: A Chroma vectorstore instance.
        k:           Number of chunks to return. Default 6.
        search_type: "mmr" (diverse) or "similarity" (pure cosine). Default "mmr".
        fetch_k:     Candidate pool for MMR re-ranking. Default 20.

    Returns:
        A configured LangChain BaseRetriever.
    """
    search_kwargs: dict = {"k": k}
    if search_type == "mmr":
        search_kwargs["fetch_k"] = fetch_k

    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
    logger.info("Created %s retriever (k=%d, fetch_k=%d)", search_type, k, fetch_k)
    return retriever
