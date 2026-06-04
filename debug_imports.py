"""
Run this script to diagnose import errors across the full project.
Output is written to debug_imports_output.txt in the same directory.
"""
import sys
import traceback

results = []

def test_import(label, fn):
    try:
        fn()
        results.append(f"[OK]   {label}")
    except Exception as e:
        results.append(f"[FAIL] {label}")
        results.append(f"       ERROR: {type(e).__name__}: {e}")
        tb = traceback.format_exc()
        for line in tb.splitlines():
            results.append(f"       {line}")

test_import("langchain_core.retrievers.BaseRetriever",
    lambda: __import__("langchain_core.retrievers", fromlist=["BaseRetriever"]))

test_import("langchain_core.documents.Document",
    lambda: __import__("langchain_core.documents", fromlist=["Document"]))

test_import("langchain_openai.ChatOpenAI",
    lambda: __import__("langchain_openai", fromlist=["ChatOpenAI"]))

test_import("langchain_chroma.Chroma",
    lambda: __import__("langchain_chroma", fromlist=["Chroma"]))

test_import("langchain_community.document_loaders.PyPDFLoader",
    lambda: __import__("langchain_community.document_loaders", fromlist=["PyPDFLoader"]))

test_import("langchain_text_splitters.RecursiveCharacterTextSplitter",
    lambda: __import__("langchain_text_splitters", fromlist=["RecursiveCharacterTextSplitter"]))

test_import("langgraph.graph.StateGraph",
    lambda: __import__("langgraph.graph", fromlist=["StateGraph", "END"]))

test_import("src.ingestion.loader",
    lambda: __import__("src.ingestion.loader", fromlist=["load_pdf"]))

test_import("src.ingestion.splitter",
    lambda: __import__("src.ingestion.splitter", fromlist=["split_documents"]))

test_import("src.retrieval.embedder",
    lambda: __import__("src.retrieval.embedder", fromlist=["build_vectorstore"]))

test_import("src.retrieval.retriever",
    lambda: __import__("src.retrieval.retriever", fromlist=["get_retriever"]))

test_import("src.generation.prompts",
    lambda: __import__("src.generation.prompts", fromlist=["QA_PROMPT"]))

test_import("src.generation.llm",
    lambda: __import__("src.generation.llm", fromlist=["build_qa_chain"]))

test_import("src.agent.classifier",
    lambda: __import__("src.agent.classifier", fromlist=["classify_intent"]))

test_import("src.workflow.graph",
    lambda: __import__("src.workflow.graph", fromlist=["run_research"]))

test_import("src.api.main (FastAPI app)",
    lambda: __import__("src.api.main", fromlist=["app"]))

output = "\n".join(results)
print(output)

with open("debug_imports_output.txt", "w", encoding="utf-8") as f:
    f.write(output + "\n")

print("\nResults also written to: debug_imports_output.txt")
