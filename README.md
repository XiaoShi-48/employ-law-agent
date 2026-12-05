```markdown
# Corrective Agentic RAG for Malaysian Employment Law (`employ-law-agent`)

A **Corrective RAG Agent** built with **LangGraph**, **ChromaDB**, and **Streamlit** that answers statutory questions strictly grounded in Malaysia's **Employment Act 1955 (Act 265, Reprint as at 1 August 2023)**.

Rather than answering every query blindly, the stateful graph validates jurisdictional scope, grades retrieved sections, expands surviving chunks to full statutory provisions, rewrites weak queries, verifies factual grounding, and safely abstains when evidence is insufficient.

---

## Architecture

```text
START
  │
  ▼
check_scope ──(sabah_sarawak / out_of_scope)──► abstain ──► END
  │ (in_scope)
  ▼
retrieve (ChromaDB top-5) ◄──┐
  │                          │
  ▼                          │ (0 relevant & rewrites < 1)
grade_documents ─────────────┴─► rewrite_query
  │
  ├─(0 relevant & max rewrites)──► abstain ──► END
  │ (relevant sections expanded to full text)
  ▼
generate (with [s.XX] citations) ──(INSUFFICIENT_EVIDENCE)──► abstain ──► END
  │
  ▼
check_grounding ──(unsupported & regens < 1, with feedback)──► generate
  │
  ├─(unsupported & max regens)──► abstain ──► END
  │ (supported)
  ▼
 END

```

### Key Design Decisions

* **TOC-Guided Parsing & Full-Section Expansion (`ingest.py`, `vectorstore.py`, `graph.py`):** Strips headers/footers and splits by the *Arrangement of Sections* (`1 section = 1 chunk`, splitting only >3,000-char sections on `\n`). After `grade_documents` filters relevant chunks, they expand to full statutory sections from `data/sections.json` so provisos and tiers aren't cut off.
* **Jurisdictional Guardrails (`check_scope`):** Separates Peninsular Malaysia & Labuan queries (**Employment Act 1955**) from **Sabah/Sarawak** (separate Labour Ordinances) and out-of-scope topics (tax, immigration).
* **Multi-Model Separation (`config.py`):** Avoids self-grading bias across OpenRouter models:
* **Generator:** `gpt-5-nano`
* **Router / Grader / Grounding Checker:** `google/gemini-2.5-flash-lite`
* **Eval Judge:** `meta-llama/llama-3.3-70b-instruct`


* **Streamlit UI (`app.py`):** Chat interface with sample prompts, `@st.cache_resource` initialization, and expandable graph traces (`status`, `path`, `[s.XX]` citations).

---

## Setup & Usage

Requires [`uv`](https://docs.astral.sh/uv/) and an `OPENROUTER_API_KEY` in `.env`.

```bash
# Install dependencies
uv sync

# 1. Parse Employment Act PDF -> data/sections.json
uv run ingest-act

# 2. Build persisted ChromaDB vector index -> chroma_db/
uv run build-vectorstore

# 3. Launch Streamlit chat UI
uv run streamlit run app.py

# 4. Or query via CLI / run the 36-question benchmark
uv run employ-law-agent "What is the maximum normal working week?"
uv run eval-agent

```

---

## Evaluation (36-Question Benchmark)

Evaluated on `eval/questions.csv` across direct lookups, multi-section synthesis, real-world scenarios, and out-of-scope edge cases:

| Metric | Baseline RAG | Agentic RAG | Impact |
| --- | --- | --- | --- |
| **Behaviour & Abstention Accuracy** (`behaviour_ok`) | 32/36 (88.9%) | **36/36 (100.0%)** | **+11.1 pp** |
| **Out-of-Scope Abstention** (`correct_abstain`) | 6/9 (66.7%) | **9/9 (100.0%)** | **0** missed abstentions (`3 → 0`) |
| **Unnecessary Refusals** (`over_abstain`) | 1 | **0** | Eliminated false refusals |
| **Strict End-to-End Accuracy** | 26/36 (72.2%) | **28/36 (77.8%)** | **+5.6 pp** |
| **Faithfulness** (`faithful`) | 27/29 (93.1%) | **26/27 (96.3%)** | **+3.2 pp** |
| **Confident Hallucinations** (`wrong_but_confident`) | 4/36 (11.1%) | **2/36 (5.6%)** | **-50%** reduction |
| **Retrieval Hit Rate** (`retrieval_hit`) | 25/27 (92.6%) | **25/27 (92.6%)** | Parity |
| **Citation Validity** (`citation_ok`) | 28/29 (96.6%) | **25/27 (92.6%)** | Verified `[s.XX]` labels |
| **Average Latency** | 17.0s | 21.2s | +4.2s verification overhead |

### Key Takeaways

* **Zero Missed Out-of-Scope Abstentions (`3 → 0`):** `check_scope` and `grade_documents` caught 100% of Sabah/Sarawak and out-of-scope prompts (`9/9`) with zero over-abstentions.
* **Halved Confident Hallucinations (`4 → 2`):** Pre-generation grading + post-generation grounding checks raised faithfulness to **96.3%**.
* **Practical Latency Trade-off (`+4.2s`):** Multi-step verification adds ~4.2s over single-shot RAG—suited for compliance/HR Q&A where accuracy outweighs sub-second speed.

---

## Limitations & Future Work

* **Dense-Only Retrieval (`25/27` hit rate):** Adding **hybrid search (BM25 + dense)** will improve recall for exact section numbers and statutory terms.
* **Unindexed Schedules & Regulations:** Eligibility thresholds (**First Schedule**) and subsidiary regulations are not yet indexed alongside the main Act text.
* **Stateless Turns:** Each chat turn currently runs independently without multi-turn pronoun resolution.

---

## Disclaimer

For educational and portfolio purposes only—not formal legal advice. Consult JTKSM or a qualified legal practitioner for specific employment matters.

```

```
