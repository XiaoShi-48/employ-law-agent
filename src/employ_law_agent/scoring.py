"""Pure scoring logic (no LLM or vector-store imports). The LLM judges are passed in as functions."""
from typing import Callable, Optional

import pandas as pd

from employ_law_agent.common import get_citations

FaithfulFn = Callable[[list, str], bool]            # (context_docs, answer) -> supported?
CorrectFn = Callable[[str, str, str], str]          # (question, reference, answer) -> correct/partial/incorrect


def parse_sections(x) -> set[str]:
    return {s.strip() for s in str(x).split(";") if s.strip() and s.strip() != "nan"}


def outcome_label(should_abstain: bool, abstained: bool, verdict: Optional[str]) -> str:
    if should_abstain:
        return "correct_abstain" if abstained else "should_have_abstained"
    if abstained:
        return "over_abstain"
    return {"correct": "correct", "partial": "partial", "incorrect": "wrong_answer"}.get(verdict, "answered_unscored")


def score_answer(row, out: dict, check_faithful: FaithfulFn, check_correct: CorrectFn) -> dict:
    """out = {answer, abstained, retrieved (RAW section numbers), context_docs (what the generator saw)}"""
    expected = parse_sections(row["expected_sections"])
    retrieved = {str(x) for x in out["retrieved"]}
    cited = {c[2:] for c in get_citations(out["answer"])}
    should_abstain = row["expected_behaviour"] == "abstain"
    abstained = out["abstained"]

    s = {
        "behaviour_ok": abstained == should_abstain,
        "retrieval_hit": None,
        "citation_ok": None,
        "faithful": None,
        "verdict": None,
    }

    # retrieval is judged on the RAW retrieved list for both systems, not the grader-filtered one
    if not should_abstain and expected:
        s["retrieval_hit"] = bool(expected & retrieved)

    if not abstained:
        # citation/faithful/correct only apply to answered questions (abstentions are covered by behaviour_ok)
        s["citation_ok"] = bool(cited) and cited <= retrieved and (not expected or bool(expected & cited))
        if out["context_docs"]:
            s["faithful"] = bool(check_faithful(out["context_docs"], out["answer"]))

    reference = str(row["reference_answer"])
    if not should_abstain and not abstained and not reference.startswith("TODO"):
        s["verdict"] = check_correct(row["question"], reference, out["answer"])

    s["outcome"] = outcome_label(should_abstain, abstained, s["verdict"])
    s["wrong_but_confident"] = s["outcome"] in ("wrong_answer", "should_have_abstained")
    s["correct_ok"] = None if s["verdict"] is None else s["verdict"] == "correct"
    return s


def frac(s: pd.Series) -> str:
    s = s.dropna().astype(bool)
    return f"{int(s.sum())}/{len(s)}"


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts (not only percentages) per system, plus an outcome table."""
    ok = results[results["outcome"] != "error"]
    summary = ok.groupby("system").agg(
        behaviour_ok=("behaviour_ok", frac),
        retrieval_hit=("retrieval_hit", frac),
        citation_ok=("citation_ok", frac),      # answered questions only
        faithful=("faithful", frac),            # answered questions only
        correct=("correct_ok", frac),           # vs the reference answer
        wrong_but_confident=("wrong_but_confident", "sum"),
        abstained=("abstained", "sum"),
        avg_latency_s=("latency", "mean"),
    ).round(1)
    outcomes = pd.crosstab(ok["outcome"], ok["system"])
    return summary, outcomes
