"""
PDF loading utilities.

Loads one or more PDFs from disk and returns a list of LangChain Document objects,
each with page_content (raw text) and metadata (source path, page number).
"""
from __future__ import annotations

import logging
import os
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

load_dotenv()

logger = logging.getLogger(__name__)


def load_pdf(file_path: str) -> List[Document]:
    """Load a single PDF and return a list of Document objects.

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        List of LangChain Document objects, one per page.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"PDF not found at path: '{file_path}'. "
            "Please check the path and try again."
        )

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = file_path

    logger.info("Loaded %d pages from '%s'", len(documents), file_path)
    return documents


def load_pdfs(file_paths: List[str]) -> List[Document]:
    """Load multiple PDFs and return all Documents concatenated.

    Args:
        file_paths: List of paths to PDF files.

    Returns:
        Combined list of Document objects from all PDFs.

    Raises:
        FileNotFoundError: If any PDF is missing.
    """
    all_documents: List[Document] = []
    for path in file_paths:
        all_documents.extend(load_pdf(path))
    logger.info("Loaded %d total pages from %d PDFs", len(all_documents), len(file_paths))
    return all_documents
