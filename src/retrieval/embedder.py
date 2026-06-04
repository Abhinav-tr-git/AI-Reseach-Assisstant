"""
Vector store utilities using ChromaDB and OpenAI embeddings.

Provides functions to build a new vector store from document chunks
and to reload an existing persisted store.
"""
from __future__ import annotations

import logging
import os
from typing import List

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

logger = logging.getLogger(__name__)

_DEFAULT_CHROMA_DIR = "./vectorstore"
_EMBEDDING_MODEL = "text-embedding-3-small"


def _get_chroma_dir() -> str:
    """Return the ChromaDB persist directory, resolved fresh from the environment.

    Reading at call-time (rather than module-import-time) ensures that
    monkeypatch and runtime env overrides are always respected.
    """
    return os.getenv("CHROMA_PERSIST_DIR", _DEFAULT_CHROMA_DIR)


def _get_embeddings() -> OpenAIEmbeddings:
    """Return an OpenAI embeddings instance, validating the API key exists."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE", None)
    
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment. Check your .env file.")
        
    # If using OpenRouter key but no base URL is set, default to OpenRouter
    if api_key.startswith("sk-or") and not base_url:
        base_url = "https://openrouter.ai/api/v1"
        
    return OpenAIEmbeddings(
        model=_EMBEDDING_MODEL, 
        api_key=api_key,
        base_url=base_url
    )


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """Embed document chunks and persist them to ChromaDB.

    Args:
        chunks: List of Document objects (output of split_documents).

    Returns:
        A Chroma vectorstore instance ready for querying.
    """
    chroma_dir = _get_chroma_dir()
    embeddings = _get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_dir,
    )
    logger.info("Built vectorstore with %d chunks at '%s'", len(chunks), chroma_dir)
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load an existing persisted ChromaDB store from disk.

    Returns:
        A Chroma vectorstore instance loaded from the configured persist directory.

    Raises:
        FileNotFoundError: If no persisted store exists at the configured directory.
    """
    chroma_dir = _get_chroma_dir()
    if not os.path.exists(chroma_dir):
        raise FileNotFoundError(
            f"No ChromaDB store found at '{chroma_dir}'. "
            "Run build_vectorstore() first to ingest documents."
        )
    embeddings = _get_embeddings()
    vectorstore = Chroma(
        persist_directory=chroma_dir,
        embedding_function=embeddings,
    )
    logger.info("Loaded existing vectorstore from '%s'", chroma_dir)
    return vectorstore
