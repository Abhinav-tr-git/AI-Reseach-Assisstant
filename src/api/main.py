"""
FastAPI application for Stage 5.

Endpoints:
  POST /upload  — ingest a PDF into the vector store
  POST /ask     — run the full LangGraph workflow on a question
  GET  /health  — health check
"""
from __future__ import annotations

import logging
import os
from asyncio import Lock
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import HealthResponse, QuestionRequest, ResearchResponse, UploadResponse
from src.ingestion.loader import load_pdf
from src.ingestion.splitter import split_documents
from src.retrieval.embedder import build_vectorstore, load_vectorstore
from src.workflow.graph import run_research, invalidate_graph_cache

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PDF_DIR = "data/pdfs"

# ---------------------------------------------------------------------------
# CORS — read allowed origins from env; never allow "*" in production
# ---------------------------------------------------------------------------
_ALLOWED_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load existing vectorstore at startup.

    Replaces the deprecated @app.on_event("startup") pattern.
    Stores shared state on app.state so it is accessible from all routes
    without relying on a global mutable module variable.
    """
    app.state.vectorstore = None
    app.state.upload_lock = Lock()      # serialises concurrent uploads

    chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./vectorstore")
    if os.path.exists(chroma_dir):
        try:
            app.state.vectorstore = await run_in_threadpool(load_vectorstore)
            logger.info("Loaded existing vectorstore from '%s'", chroma_dir)
        except Exception as e:
            logger.warning("Could not load existing vectorstore: %s", e)

    yield   # application runs here
    # Shutdown cleanup (add resource teardown here if needed)


app = FastAPI(
    title="AI Research Assistant",
    description="Upload PDFs and ask natural-language questions with cited answers.",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.post("/upload", response_model=UploadResponse, summary="Upload and ingest a PDF")
async def upload_pdf(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    """Accept a PDF file upload, ingest it into the vector store.

    Uses run_in_threadpool to keep blocking ingestion I/O off the event loop.
    An asyncio.Lock serialises concurrent uploads to avoid race conditions on
    the shared vectorstore reference.

    Args:
        request: Starlette request object (provides access to app.state).
        file:    Multipart PDF file upload.

    Returns:
        UploadResponse with filename and number of chunks ingested.
    """
    # —— Validate file type ——
    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Inspect magic bytes to guard against renamed files
    header = await file.read(5)
    await file.seek(0)
    if header != b"%PDF-":
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    os.makedirs(PDF_DIR, exist_ok=True)
    save_path = os.path.join(PDF_DIR, file.filename)

    contents = await file.read()
    await run_in_threadpool(lambda: open(save_path, "wb").write(contents))

    async with request.app.state.upload_lock:
        try:
            docs = await run_in_threadpool(load_pdf, save_path)
            chunks = await run_in_threadpool(split_documents, docs)
            request.app.state.vectorstore = await run_in_threadpool(build_vectorstore, chunks)
            invalidate_graph_cache()   # force graph recompilation for new vectorstore
            logger.info("Ingested '%s' → %d chunks", file.filename, len(chunks))
            return UploadResponse(
                message=f"Successfully ingested '{file.filename}'.",
                chunks_ingested=len(chunks),
                filename=file.filename,
            )
        except Exception as e:
            logger.error("Ingestion error: %s", e)
            raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/ask", response_model=ResearchResponse, summary="Ask a research question")
async def ask_question(request: Request, body: QuestionRequest) -> ResearchResponse:
    """Run the full LangGraph workflow on the user's question.

    Args:
        request: Starlette request object (provides access to app.state).
        body:    QuestionRequest with a non-empty question string.

    Returns:
        ResearchResponse with intent, answer, and citations.
    """
    vs = request.app.state.vectorstore
    if vs is None:
        return ResearchResponse(
            intent="ERROR",
            answer="No documents have been loaded yet. Please upload a PDF first.",
            citations="",
        )

    try:
        result = await run_in_threadpool(run_research, body.question, vs)
        return ResearchResponse(**result)
    except Exception as e:
        logger.error("Research workflow error: %s", e)
        raise HTTPException(status_code=500, detail=f"Research failed: {str(e)}")


@app.get("/health", response_model=HealthResponse, summary="Service health check")
def health(request: Request) -> HealthResponse:
    """Return the service status and whether documents are loaded."""
    return HealthResponse(
        status="ok",
        documents_loaded=request.app.state.vectorstore is not None,
    )


@app.get("/", include_in_schema=False)
def root_redirect():
    """Redirect the root URL to the interactive API documentation."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")
