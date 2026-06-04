"""
Streamlit frontend for Stage 5.

Connects to the FastAPI backend at localhost:8000.
Allows uploading PDFs and asking research questions with a polished UI.
"""
from __future__ import annotations

import html

import requests
import streamlit as st

API_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark, premium feel
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f1117; }

    .stTextInput > div > div > input {
        background: #1e2130;
        border: 1px solid #3d4166;
        border-radius: 8px;
        color: #e8eaf6;
        padding: 10px 14px;
    }

    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    .intent-badge {
        display: inline-block;
        background: #667eea22;
        border: 1px solid #667eea;
        color: #a78bfa;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 16px;
    }

    .answer-box {
        background: #1a1d2e;
        border-left: 3px solid #667eea;
        border-radius: 8px;
        padding: 20px 24px;
        margin: 10px 0;
        line-height: 1.7;
    }

    .citation-box {
        background: #12141f;
        border: 1px solid #2d3058;
        border-radius: 8px;
        padding: 14px 18px;
        font-family: 'Courier New', monospace;
        font-size: 13px;
        color: #94a3b8;
    }

    .health-ok { color: #34d399; font-weight: 600; }
    .health-err { color: #f87171; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("## 🔬 AI Research Assistant")
st.markdown("Upload a research paper — ask questions, get cited answers powered by GPT-4o-mini.")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar — PDF upload + health status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📄 Document Upload")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_file:
        if st.button("⚡ Ingest PDF", use_container_width=True):
            with st.spinner("Processing document…"):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                    resp = requests.post(f"{API_URL}/upload", files=files, timeout=120)
                    data = resp.json()
                    if resp.status_code == 200:
                        st.success(f"✅ {data.get('message', 'Ingested successfully')}")
                        st.info(f"📦 {data.get('chunks_ingested', '?')} chunks stored")
                    else:
                        st.error(f"❌ {data.get('detail', 'Upload failed')}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to API. Is the FastAPI server running?")

    st.divider()
    st.markdown("### 🔌 API Status")
    try:
        health_resp = requests.get(f"{API_URL}/health", timeout=3)
        hdata = health_resp.json()
        st.markdown(f'<span class="health-ok">● Online</span>', unsafe_allow_html=True)
        docs_status = "✅ Documents loaded" if hdata.get("documents_loaded") else "⚠️ No documents"
        st.caption(docs_status)
    except requests.exceptions.ConnectionError:
        st.markdown('<span class="health-err">● Offline — start FastAPI server</span>', unsafe_allow_html=True)
        st.caption("`uvicorn src.api.main:app --reload --port 8000`")
    except Exception as e:
        st.error(f"Health check error: {e}")

    st.divider()
    st.markdown("### 💡 Example Questions")
    examples = [
        "Summarise this paper",
        "What is the BLEU score?",
        "Explain the attention mechanism",
        "Compare encoder and decoder",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["prefill_question"] = ex

# ---------------------------------------------------------------------------
# Main — Q&A interface
# ---------------------------------------------------------------------------
col1, col2 = st.columns([3, 1])

prefill = st.session_state.pop("prefill_question", "")
with col1:
    question = st.text_input(
        "Your question",
        value=prefill,
        placeholder="e.g. What is the main contribution of this paper?",
        label_visibility="collapsed",
    )

with col2:
    ask_clicked = st.button("🔍 Ask", use_container_width=True)

if ask_clicked and question.strip():
    with st.spinner("Thinking…"):
        try:
            resp = requests.post(
                f"{API_URL}/ask",
                json={"question": question},
                timeout=60,
            )
            data = resp.json()

            if resp.status_code == 200:
                intent = data.get("intent", "UNKNOWN")
                answer = data.get("answer", "")
                citations = data.get("citations", "")

                st.markdown(
                    f'<div class="intent-badge">🎯 Intent: {intent}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("#### 📝 Answer")
                # Escape LLM output before injecting into HTML to prevent XSS.
                safe_answer = html.escape(answer).replace("\n", "<br>")
                st.markdown(f'<div class="answer-box">{safe_answer}</div>', unsafe_allow_html=True)

                if citations:
                    st.markdown("#### 📚 Citations")
                    st.markdown(f'<div class="citation-box">{citations.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

            else:
                st.error(f"Error: {data.get('detail', 'Unknown error')}")

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot reach the API. Make sure the FastAPI server is running on port 8000.")
        except Exception as e:
            st.error(f"Unexpected error: {e}")

elif ask_clicked and not question.strip():
    st.warning("Please enter a question first.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption("Powered by LangChain · LangGraph · ChromaDB · GPT-4o-mini")
