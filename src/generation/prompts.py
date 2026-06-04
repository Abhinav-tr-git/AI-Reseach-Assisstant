"""
Prompt templates for all query intents.

Each PromptTemplate is grounded — the LLM is instructed to answer only from
the provided context and to cite the page numbers it draws from.
"""
from __future__ import annotations

from langchain_core.prompts import PromptTemplate

# ---------------------------------------------------------------------------
# QA / ANSWER prompt — for specific factual questions
# ---------------------------------------------------------------------------
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert research assistant. Use ONLY the provided \
context to answer the question. If the context does not contain enough \
information to answer, say "I don't have enough information in the provided \
documents to answer this."

Context:
{context}

Question: {question}

Instructions:
- Be concise and direct.
- If you cite a fact, note which document page it came from.
- Format your answer in clear paragraphs.

Answer:""",
)

# ---------------------------------------------------------------------------
# SUMMARY prompt — for "summarise this paper" style requests
# ---------------------------------------------------------------------------
SUMMARY_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a research assistant. Summarise the following document \
excerpts into a structured summary.

Context:
{context}

Request: {question}

Produce a summary with these sections:
1. **Main Topic** — One sentence describing the paper's focus.
2. **Key Findings** — 3–5 bullet points of the most important results.
3. **Methodology** — How the research was conducted (if described).
4. **Conclusions** — What the authors concluded and recommended.

Summary:""",
)

# ---------------------------------------------------------------------------
# EXPLAIN prompt — for concept explanation requests
# ---------------------------------------------------------------------------
EXPLAIN_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert research assistant who explains complex \
concepts in plain English.

Context:
{context}

Question: {question}

Instructions:
- Explain the concept clearly for a technical but non-specialist audience.
- Use analogies where helpful.
- Reference the source document pages where relevant.
- Keep your explanation to 3–5 paragraphs.

Explanation:""",
)

# ---------------------------------------------------------------------------
# COMPARE prompt — for comparison requests across topics or documents
# ---------------------------------------------------------------------------
COMPARE_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert research assistant. Use ONLY the provided \
context to compare the items the user asks about.

Context:
{context}

Question: {question}

Instructions:
- Produce a side-by-side comparison.
- Use a markdown table if there are clear attributes to compare.
- Highlight similarities and key differences.
- Cite page numbers where facts are drawn from.

Comparison:""",
)

# ---------------------------------------------------------------------------
# Intent → Prompt mapping (used by router and graph nodes)
# ---------------------------------------------------------------------------
INTENT_PROMPT_MAP: dict[str, PromptTemplate] = {
    "SUMMARIZE": SUMMARY_PROMPT,
    "EXPLAIN": EXPLAIN_PROMPT,
    "COMPARE": COMPARE_PROMPT,
    "ANSWER": QA_PROMPT,
}
