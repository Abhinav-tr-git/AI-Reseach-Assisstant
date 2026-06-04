"""
Intent classifier for Stage 3 routing.

Uses gpt-oss-120b at temperature=0 to deterministically classify user questions
into one of four intents: SUMMARIZE, EXPLAIN, COMPARE, ANSWER.
"""
from __future__ import annotations

import logging
import os

import openai
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from src.generation.llm import _get_llm

load_dotenv()

logger = logging.getLogger(__name__)

VALID_INTENTS = {"SUMMARIZE", "EXPLAIN", "COMPARE", "ANSWER"}

INTENT_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""Classify the user's question into exactly one of these intents:
- SUMMARIZE  : user wants a summary of a document or section
- EXPLAIN    : user wants a concept explained or clarified
- COMPARE    : user wants to compare two or more things
- ANSWER     : user wants a specific factual answer

Question: {question}

Respond with ONLY the intent label (one word, uppercase). No explanation.""",
)


def classify_intent(question: str) -> str:
    """Classify the user's question into a routing intent.

    Uses a zero-temperature LLM call for deterministic, reproducible results.
    Reuses the cached ChatOpenAI instance from llm._get_llm().

    Args:
        question: The user's natural-language question.

    Returns:
        One of: "SUMMARIZE", "EXPLAIN", "COMPARE", "ANSWER".
        Defaults to "ANSWER" on any API error or unexpected response.
    """
    # _get_llm() validates the API key and raises ValueError if missing
    llm = _get_llm(temperature=0)

    try:
        prompt = INTENT_PROMPT.format(question=question)
        response = llm.invoke(prompt)
        intent = response.content.strip().upper()

        if intent not in VALID_INTENTS:
            logger.warning("Unexpected intent '%s' — defaulting to ANSWER", intent)
            return "ANSWER"

        logger.info("Classified question as: %s", intent)
        return intent

    except openai.APIError as e:
        logger.error("OpenAI API error during classification: %s", e)
        return "ANSWER"
