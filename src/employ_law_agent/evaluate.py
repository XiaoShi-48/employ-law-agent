"""Baseline vs agent on the same questions.  Run:  python -m employ_law_agent.evaluate [--limit N] [--repeat K] [--resume]"""
import argparse
import time
import traceback
import uuid

import pandas as pd
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openrouter import ChatOpenRouter

from employ_law_agent.baseline import baseline_answer
from employ_law_agent.common import format_context, get_citations
from employ_law_agent.config import JUDGE_MODEL, QUESTIONS_PATH, RESULTS_PATH
from employ_law_agent.graph import GROUNDING_PROMPT, build_agent, initial_state
from employ_law_agent.schemas import CorrectnessSchema, GroundingSchema
from employ_law_agent.scoring import score_answer, summarize

CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade an answer about the Malaysian Employment Act 1955 against a reference answer written by an expert. "
               "correct: states the key facts of the reference and nothing that contradicts it. "
               "partial: right but incomplete (a key fact or condition is missing). "
               "incorrect: contradicts the reference, gives wrong numbers, or answers a different question. "
               "Ignore formatting, citations and extra detail that does not contradict the reference."),
    ("human", "Question: {question}\n\nReference answer: {reference}\n\nAnswer to grade: {answer}"),
])


def build_judges():
    """A third model judges, so neither the generator nor the checker marks its own homework."""
    judge_llm = ChatOpenRouter(model=JUDGE_MODEL, max_tokens=512)
    grounding = GROUNDING_PROMPT | judge_llm.with_structured_output(GroundingSchema)
    correctness = CORRECTNESS_PROMPT | judge_llm.with_structured_output(CorrectnessSchema)

    def check_faithful(docs, answer):
        return grounding.invoke({"context": format_context(docs), "answer": answer}).supported

    def check_correct(question, reference, answer):
        return correctness.invoke({"question": question, "reference": reference, "answer": answer}).verdict

    return check_faithful, check_correct


def _run_baseline(question: str, qid) -> dict:
    b = baseline_answer(question)
    return {"answer": b["answer"], "abstained": b["abstained"], "retrieved": b["retrieved"],
            "context_docs": b["documents"], "reason": "", "path": "retrieve > generate", "latency": b["latency"]}


def _make_agent_runner(agent):
    def run(question: str, qid) -> dict:
        start = time.time()
        a = agent.invoke(initial_state(question), {"configurable": {"thread_id": f"eval-{qid}-{uuid.uuid4().hex[:8]}"}})
        return {"answer": a["answer"], "abstained": a["status"] == "abstained", "retrieved": a["retrieved"],
                "context_docs": a["documents"], "reason": a["abstain_reason"], "path": " > ".join(a["path"]),
                "latency": time.time() - start}
    return run


def _with_retry(fn, *args, tries: int = 3):
    for attempt in range(tries):
        try:
            return fn(*args)
        except Exception:
            print(f"  attempt {attempt + 1}/{tries} failed:")
            traceback.print_exc()                      # full traceback, so the failing line is visible
            time.sleep(5 * (attempt + 1))
    return None


def run_evaluation(limit: int | None = None, repeat: int = 1, resume: bool = False) -> pd.DataFrame:
    load_dotenv()
    questions = pd.read_csv(QUESTIONS_PATH)
    if limit:
        questions = questions.head(limit)

    check_faithful, check_correct = build_judges()
    systems = [("baseline", _run_baseline), ("agentic", _make_agent_runner(build_agent()))]

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    done: set[tuple[int, int, str]] = set()
    if resume and RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)
        if "run" not in existing.columns:
            existing["run"] = 1
        existing = existing[existing["outcome"] != "error"]
        rows = existing.to_dict("records")
        done = {(int(r["run"]), int(r["id"]), str(r["system"])) for r in rows}
        print(f"Resuming from {RESULTS_PATH}: skipping {len(done)} completed evaluations.")

    for run_idx in range(1, repeat + 1):
        for _, row in questions.iterrows():
            qid = int(row["id"])
            if all((run_idx, qid, name) in done for name, _ in systems):
                continue
            for name, runner in systems:
                if (run_idx, qid, name) in done:
                    continue
                base = {"run": run_idx, "id": qid, "category": row["category"], "system": name}
                out = _with_retry(runner, row["question"], qid)
                if out is None:
                    rows.append({**base, "outcome": "error"})
                    continue
                scored = _with_retry(score_answer, row, out, check_faithful, check_correct)
                if scored is None:
                    rows.append({**base, "outcome": "error"})
                    continue
                rows.append({
                    **base,
                    "abstained": out["abstained"],
                    "abstain_reason": out["reason"],
                    "latency": out["latency"],
                    "path": out["path"],
                    "retrieved": ";".join(sorted(set(map(str, out["retrieved"])))),
                    "kept": ";".join(sorted({str(d["section_no"]) for d in out["context_docs"]})),
                    "cited": ";".join(get_citations(out["answer"])),
                    "answer": out["answer"],
                    **scored,
                })
            pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
            print(f"[Run {run_idx}/{repeat}] Completed question {qid}/{len(questions)}")

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions (smoke test)")
    parser.add_argument("--repeat", type=int, default=1, help="number of evaluation passes to run")
    parser.add_argument("--resume", action="store_true", help="skip (run, id, system) pairs already saved in results CSV")
    args = parser.parse_args()
    results = run_evaluation(args.limit, args.repeat, args.resume)

    summary, outcomes = summarize(results)
    print("\n=== Evaluation Summary (Aggregated) ===")
    print(summary.to_string())
    print("\n=== Outcomes ===")
    print(outcomes.to_string())
    print(f"\nerrors: {int((results['outcome'] == 'error').sum())}  |  saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()