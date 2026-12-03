import argparse
import time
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
    ("system", "You grade an answer about the Malaysian Employment Act 1955 against a reference answer written by an expert."
     "correct: states the key facts of the reference and nothing that contradicts it."
     "partial: right but incomplete (a key fact or condition is missing)."
     "incorrect: contradicts the reference, gives wrong numbers, or answers a different question."
     "Ignore formatting, citations and extra detail that does not contradict the reference."),
     ("human","Question: {question}\n\nReference answer: {reference}\n\nAnswer to grade: {answer}"),
])

def build_judges():
    """A third model judges, so neither the generator nor the checker marks its own homework."""
    judge_llm = ChatOpenRouter(model=JUDGE_MODEL)
    grounding = GROUNDING_PROMPT | judge_llm.with_structured_output(GroundingSchema)
    correctness = CORRECTNESS_PROMPT | judge_llm.with_structured_output(CorrectnessSchema)

    def check_faithful(docs, answer):
        return grounding.invoke({"context": format_context(docs),
                                 "answer": answer}).supported

    def check_correct(question, reference, answer):
        return correctness.invoke({"question": question, 
                                   "reference": reference,
                                   "answer": answer}).verdict

    return check_faithful, check_correct

def _run_baseline(question: str, qid) -> dict:
    b = baseline_answer(question)
    return { "answer": b["answer"],
            "abstained": b["abstained"],
            "retrieved": b["retrieved"],
            "context_docs": b["documents",
            "reason": "",
            "path": "retrieve > generate",
            "latency": b["latency"]]}

def _make_agent_runner(agent):
    def run(question: str, qid) -> dict:
        start = time.time()
        a = agent.invoke(initial_state(question), 
                            {"configurable": {"thread_id": f"eval-{qid}-{uuid.uuid4().hex[:8]}"}})
        return { "answer": a["answer"],
                    "abstained": a["status"] == "abstained",
                    "retrieved": a["documents"],
                    "reason": a["abstain_reason"],
                    "path": " > ".join(a["path"]),
                    "latency": time.time() - start}
    return run

def _with_retry(fn, *args, tries: int = 3):
    for attempt in range(tries):
        try: 
            return fn(*args)
        except Exception as exc:
            print(f" retry {attempt + 1}/{tries}: {exc}")
            time.sleep(5 * (attempt + 1))
    return None

def run_evaluation(limit: int | None = None) -> pd.DataFrame:
    load_dotenv()
    questions = pd.read_csv(QUESTIONS_PATH)
    if limit:
        questions = questions.head(limit)

    check_faithful, check_correct = build_judges()
    systems = [("baseline", _run_baseline),
               ("agentic", _make_agent_runner(build_agent()))]

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in questions.iterrowss():
        for name, runner in systems:

            base = {"id": row["id"], 
                    "category": row["category"],
                    "system": name}

            out = _with_retry(runner, row["question"], row["id"])

            if out is None:
                rows.append({**base, "outcome": "error"})
                continue

            rows.append({
                **base,
                "abstained": out["abstained"],
                "abstained_reason": out["reason"],
                "latency": out["latency"],
                "path": out["path"],
                "retrieved": ";".join(sorted(set(map(str, out["retrieved"])))),
                "kept": ";".join(sorted({str(d["section_no"]) for d in out["context_docs"]})),
                "cited": ";".join(get_citations(out["answer"])),
                "answer": out["answer"],
                **score_answer(row, out, check_faithful, check_correct),
            })
        pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)   # saved after every question
        print(f"Completed question {row['id']}/{len(questions)}")

    return pd.DataFrame(rows)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions (smoke test)")
    results = run_evaluation(parser.parse_args().limit)

    summary, outcomes = summarize(results)
    print("\n=== Evaluation Summary ===")
    print(summary.to_string())
    print("\n=== Outcomes ===")
    print(outcomes.to_string())
    print(f"\nerrors: {int((results['outcome'] == 'error').sum())}  |  saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()