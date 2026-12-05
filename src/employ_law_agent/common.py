"""Helpers shared by the baseline, the agent and the evaluation (single definition on purpose)."""
import re

from employ_law_agent.config import INSUFFICIENT


def format_context(docs: list[dict]) -> str:
    """One labelled block per section, e.g. [s.60A], so the LLM can cite it."""
    return "\n\n".join(f"[s.{d['section_no']}] {d['section_title']}\n{d['content']}" for d in docs)


def get_citations(answer: str) -> list[str]:
    """Every 's.xxx' inside any [...] bracket: handles [s.24(8)] and [s.12, s.13]."""
    found: set[str] = set()
    for bracket in re.findall(r"\[([^\]]*)\]", answer):
        for m in re.findall(r"s\.\s*([0-9]+[A-Za-z]*)", bracket):
            found.add(f"s.{m}")
    return sorted(found)


def is_abstain(answer: str) -> bool:
    """True only if the reply STARTS with the abstain token (a mid-text mention is not an abstention)."""
    return answer.strip().upper().startswith(INSUFFICIENT)
