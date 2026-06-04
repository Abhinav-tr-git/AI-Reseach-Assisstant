"""
Stage 1 CLI smoke test.

Run from the project root:
    python main_stage1.py

Demonstrates the full Stage 1 pipeline:
  load PDF → split → embed → RetrievalQA → interactive Q&A loop
"""
from __future__ import annotations

import sys
import os

# Ensure src/ is on the path when running from project root
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from src.ingestion.loader import load_pdf
from src.ingestion.splitter import split_documents
from src.retrieval.embedder import build_vectorstore, load_vectorstore
from src.generation.llm import build_qa_chain, ask, format_citations

PDF_PATH = "data/pdfs/attention.pdf"   # Replace with your PDF path


def main() -> None:
    """Run the Stage 1 interactive Q&A loop."""
    # -----------------------------------------------------------------------
    # 1. Load PDF
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  AI Research Assistant — Stage 1 Smoke Test")
    print("=" * 60)

    try:
        docs = load_pdf(PDF_PATH)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print(f"\nTip: Download a sample PDF with:")
        print(f"  curl -L https://arxiv.org/pdf/1706.03762 -o {PDF_PATH}")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # 2. Split into chunks
    # -----------------------------------------------------------------------
    chunks = split_documents(docs)

    # -----------------------------------------------------------------------
    # 3. Build or load vectorstore
    # -----------------------------------------------------------------------
    chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./vectorstore")
    if os.path.exists(chroma_dir) and os.listdir(chroma_dir):
        print(f"\n[Embedder] Loading existing vectorstore from '{chroma_dir}'")
        vs = load_vectorstore()
    else:
        vs = build_vectorstore(chunks)

    # -----------------------------------------------------------------------
    # 4. Build QA chain
    # -----------------------------------------------------------------------
    chain = build_qa_chain(vs)

    print("\n✅ Ready! Type a question about the PDF or 'quit' to exit.\n")
    print("-" * 60)

    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not question:
            continue

        result = ask(chain, question)
        print(f"\n{'─'*60}")
        print(f"Answer:\n{result['answer']}")
        print(f"\nCitations:\n{format_citations(result['sources'])}")
        print(f"{'─'*60}")


if __name__ == "__main__":
    main()
