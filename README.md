# AI Research Assistant

A production-grade RAG system that lets you upload PDFs and ask natural-language questions
with cited, structured answers powered by LangChain, LangGraph, ChromaDB, and GPT-4o-mini.

---

## Quickstart

### 1. Install dependencies
```bash
cd ai_research_assistant
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Add a PDF
Place any PDF in `data/pdfs/`. A good test PDF is the Transformer paper:
```bash
curl -L https://arxiv.org/pdf/1706.03762 -o data/pdfs/attention.pdf
```

---

## Running Each Stage

| Stage | Command | Description |
|-------|---------|-------------|
| 1 | `python main_stage1.py` | CLI chat with a single PDF |
| 5 API | `uvicorn src.api.main:app --reload --port 8000` | REST API |
| 5 UI  | `streamlit run ui/app.py` | Web interface |

## Running Tests
```bash
pytest tests/ -v
```

---

## Project Structure

```
ai_research_assistant/
├── .env                    # Your API keys (never commit this)
├── .env.example            # Template
├── requirements.txt
├── main_stage1.py          # Stage 1 CLI smoke test
├── data/pdfs/              # Upload PDFs here
├── vectorstore/            # ChromaDB persistence (auto-created)
├── src/
│   ├── ingestion/          # PDF loading + chunking
│   ├── retrieval/          # Embeddings + vector store
│   ├── generation/         # Prompts + LLM chains
│   ├── agent/              # Intent classifier + router
│   ├── workflow/           # LangGraph state machine
│   └── api/                # FastAPI backend
├── ui/app.py               # Streamlit frontend
└── tests/                  # pytest test suite
```

---

## Architecture (Stages 1–5)

```
PDF → Load → Chunk → Embed → ChromaDB
                                 ↓
Question → Classify Intent → Retrieve (MMR k=6)
                                 ↓
                         Generate Answer (GPT-4o-mini)
                                 ↓
                         Format Citations → Response
```

Stage 4 adds a LangGraph state machine with a conditional retrieval loop.
Stage 5 wraps everything in FastAPI + Streamlit.
