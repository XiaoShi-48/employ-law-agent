"""Offline tests (no API calls, no vector store). Run:  pytest tests/test_step1.py"""
import pandas as pd
import pytest

from employ_law_agent import graph
from employ_law_agent.common import get_citations, is_abstain
from employ_law_agent.schemas import initial_state
from employ_law_agent.scoring import outcome_label, score_answer, summarize


# ---------- helpers ----------
def test_get_citations_handles_subsections_and_lists():
    text = "a [s.24(8)] b [s.12, s.13] c [s.60A][s.60A(3)(a)] d [other] e [s.60FA]"
    assert get_citations(text) == ["s.12", "s.13", "s.24", "s.60A", "s.60FA"]


def test_is_abstain_is_not_a_substring_test():
    assert is_abstain("INSUFFICIENT_EVIDENCE")
    assert is_abstain("  insufficient_evidence.")
    assert not is_abstain("Notice is 4 weeks [s.12]. For part 2: INSUFFICIENT_EVIDENCE")


# ---------- scoring ----------
def _row(**kw):
    base = {"id": 1, "category": "direct", "question": "max week?", "reference_answer": "45 hours",
            "expected_sections": "60A", "expected_behaviour": "answer"}
    return pd.Series({**base, **kw})


def _out(answer, retrieved, abstained=False):
    return {"answer": answer, "abstained": abstained, "retrieved": retrieved,
            "context_docs": [] if abstained else [{"section_no": "60A"}]}


YES = lambda docs, answer: True
CORRECT = lambda q, ref, ans: "correct" if "45" in ans else "incorrect"


def test_correct_answer():
    s = score_answer(_row(), _out("45 hours [s.60A]", ["60", "60A", "60A"]), YES, CORRECT)
    assert s["outcome"] == "correct" and s["citation_ok"] and s["retrieval_hit"] and not s["wrong_but_confident"]


def test_wrong_answer_is_flagged_even_if_faithful():
    s = score_answer(_row(), _out("36 days [s.60A]", ["60A"]), YES, CORRECT)
    assert s["outcome"] == "wrong_answer" and s["faithful"] and s["wrong_but_confident"]


def test_over_abstain_has_no_citation_score():
    s = score_answer(_row(), _out("INSUFFICIENT_EVIDENCE", ["60"], True), YES, CORRECT)
    assert s["outcome"] == "over_abstain" and s["citation_ok"] is None and s["retrieval_hit"] is False


def test_citing_something_not_retrieved_fails_citation():
    s = score_answer(_row(), _out("45 hours [s.99]", ["60A"]), YES, CORRECT)
    assert s["citation_ok"] is False


def test_answering_an_unanswerable_question():
    row = _row(expected_sections=float("nan"), expected_behaviour="abstain", reference_answer="Abstain")
    assert score_answer(row, _out("Sabah gets X [s.1]", ["1"]), YES, CORRECT)["outcome"] == "should_have_abstained"
    assert score_answer(row, _out("INSUFFICIENT_EVIDENCE", [], True), YES, CORRECT)["outcome"] == "correct_abstain"


def test_todo_reference_is_not_judged():
    s = score_answer(_row(reference_answer="TODO decide"), _out("45 hours [s.60A]", ["60A"]), YES, CORRECT)
    assert s["outcome"] == "answered_unscored" and s["correct_ok"] is None


def test_summarize_counts():
    rows = [
        {"system": "baseline", "outcome": "correct", "behaviour_ok": True, "retrieval_hit": True, "citation_ok": True,
         "faithful": True, "correct_ok": True, "wrong_but_confident": False, "abstained": False, "latency": 10.0},
        {"system": "agentic", "outcome": "over_abstain", "behaviour_ok": False, "retrieval_hit": True, "citation_ok": None,
         "faithful": None, "correct_ok": None, "wrong_but_confident": False, "abstained": True, "latency": 20.0},
    ]
    summary, outcomes = summarize(pd.DataFrame(rows))
    assert summary.loc["baseline", "correct"] == "1/1" and summary.loc["agentic", "citation_ok"] == "0/0"
    assert outcomes.loc["over_abstain", "agentic"] == 1


# ---------- the agent graph with fake models ----------
class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Chain:
    def __init__(self, fn):
        self.fn = fn

    def invoke(self, d):
        return self.fn(d)


def _doc(no):
    return {"content": f"text of {no}", "section_no": no, "section_title": f"title {no}"}


def _run(monkeypatch, *, retrievals, grades, generate_answers, grounding=True):
    calls = {"retrieve": iter(retrievals), "grade": iter(grades), "generate": iter(generate_answers)}
    chains = {
        "scope": _Chain(lambda d: _Obj(category="in_scope")),
        "grade": _Chain(lambda d: _Obj(relevant_ids=next(calls["grade"]))),
        "rewrite": _Chain(lambda d: _Obj(content="hours of work")),
        "grounding": _Chain(lambda d: _Obj(supported=grounding, unsupported_claims=["x"])),
        "generate": _Chain(lambda d: _Obj(content=next(calls["generate"]))),
    }
    monkeypatch.setattr(graph, "_get_chains", lambda: chains)
    monkeypatch.setattr(graph, "retrieve_docs", lambda q: next(calls["retrieve"]))
    return graph.build_agent().invoke(initial_state("q"), {"configurable": {"thread_id": "t"}})


def test_agent_keeps_raw_retrieved_and_filtered_documents(monkeypatch):
    r = _run(monkeypatch, retrievals=[[_doc("60A"), _doc("60")]], grades=[[0]], generate_answers=["45 hours [s.60A]"])
    assert r["status"] == "answered"
    assert r["retrieved"] == ["60A", "60"]                       # raw, before grading
    assert [d["section_no"] for d in r["documents"]] == ["60A"]  # what the generator saw


def test_agent_rewrite_accumulates_retrieved(monkeypatch):
    r = _run(monkeypatch, retrievals=[[_doc("1")], [_doc("60A")]], grades=[[], [0]], generate_answers=["ok [s.60A]"])
    assert "rewrite_query" in r["path"] and r["status"] == "answered"
    assert r["retrieved"] == ["1", "60A"]


def test_agent_abstains_on_insufficient(monkeypatch):
    r = _run(monkeypatch, retrievals=[[_doc("60A")]], grades=[[0]], generate_answers=["INSUFFICIENT_EVIDENCE"])
    assert r["status"] == "abstained" and r["abstain_reason"] == "no_evidence"


def test_partial_answer_mentioning_token_is_not_an_abstention(monkeypatch):
    r = _run(monkeypatch, retrievals=[[_doc("12")]], grades=[[0]],
             generate_answers=["Notice is 4 weeks [s.12]. Rest: INSUFFICIENT_EVIDENCE"])
    assert r["status"] == "answered"


def test_agent_gives_up_after_one_regeneration(monkeypatch):
    r = _run(monkeypatch, retrievals=[[_doc("60A")]], grades=[[0]], generate_answers=["a [s.60A]", "b [s.60A]"], grounding=False)
    assert r["status"] == "abstained" and r["abstain_reason"] == "unsupported"
