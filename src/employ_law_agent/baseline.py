"""Baseline RAG (no agent): retrieve top-k -> generate. Same prompt and model as the agent's generator."""
import time
from functools import lru_cache

from langchain_openrouter import ChatOpenRouter

from employ_law_agent.common import format_context, is_abstain
from employ_law_agent.config import GENERATOR_MODEL
from employ_law_agent.graph import GENERATE_PROMPT
from employ_law_agent.vectorstore import retrieve_docs


@lru_cache(maxsize=1)
def _get_chain():
    return GENERATE_PROMPT | ChatOpenRouter(model=GENERATOR_MODEL)


def baseline_answer(question: str) -> dict:
    start = time.time()
    docs = retrieve_docs(question)
    answer = _get_chain().invoke(
        {"context": format_context(docs), "question": question, "feedback": ""}
    ).content.strip()
    return {
        "answer": answer,
        "documents": docs,
        "retrieved": [d["section_no"] for d in docs],
        "abstained": is_abstain(answer),
        "latency": time.time() - start,
    }
