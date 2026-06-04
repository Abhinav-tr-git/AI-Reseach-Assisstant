"""
Pydantic request/response schemas for the FastAPI backend.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """Request body for the /ask endpoint."""
    question: str = Field(..., min_length=3, description="The user's research question.")


class ResearchResponse(BaseModel):
    """Response body for the /ask endpoint."""
    intent: str = Field(..., description="Detected intent: SUMMARIZE, EXPLAIN, COMPARE, or ANSWER.")
    answer: str = Field(..., description="The generated answer.")
    citations: str = Field(..., description="Formatted citation block with page references.")


class UploadResponse(BaseModel):
    """Response body for the /upload endpoint."""
    message: str
    chunks_ingested: int
    filename: str


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""
    status: str
    documents_loaded: bool
