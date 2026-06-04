"""
Text splitting utilities.

Splits LangChain Documents into overlapping chunks for vector embedding.
Preserves source/page metadata and adds a chunk_id to each chunk.
"""
from __future__ import annotations

import logging
from typing import List

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

logger = logging.getLogger(__name__)


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Split documents into overlapping text chunks.

    Uses RecursiveCharacterTextSplitter to break documents at natural
    boundaries (paragraphs → lines → sentences → words).

    Args:
        documents:     List of LangChain Document objects to split.
        chunk_size:    Maximum characters per chunk (~250 tokens). Default 1000.
        chunk_overlap: Characters shared between adjacent chunks. Default 200.

    Returns:
        List of smaller Document objects with preserved metadata and chunk_id.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    logger.info(
        "Split %d documents into %d chunks (size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks
