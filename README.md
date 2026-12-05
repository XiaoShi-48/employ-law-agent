Here is the updated, copy-paste-ready `README.md` reflecting your full-section expansion (`data/sections.json` lookup in `grade_documents`), structured two-part generation prompt, `meta-llama/llama-3.3-70b-instruct` judge model, no public demo link, and zero leftover citation tags:

```markdown
# Corrective Agentic RAG System for Malaysian Employment Law (`employ-law-agent`)

An end-to-end **Corrective Retrieval-Augmented Generation (RAG) Agent** built with **LangGraph**, **ChromaDB**, and **Streamlit** to answer statutory questions grounded strictly in Malaysia's **Employment Act 1955 (Act 265, Reprint as at 1 August 2023)**.

Unlike a linear RAG chain that blindly answers every prompt, this system operates as a stateful graph that validates jurisdictional scope, grades retrieved statutory sections, expands relevant chunks to full statutory provisions, rewrites weak queries, verifies factual grounding against source text, and safely abstains when evidence is insufficient.

---

## Architecture

### Agentic Control Flow (`LangGraph`)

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
  │ (relevant sections kept & expanded to full text)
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

### Key Engineering Decisions

* **TOC-Guided Statutory Parsing (`ingest.py`):** Parses raw PDF pages by stripping running headers, footers, and footnotes, then uses the *Arrangement of Sections* to segment the body into clean statutory sections without splitting on numbered sub-clauses.
* **Structure-Aware Chunking & Full-Section Expansion (`vectorstore.py`, `graph.py`):** Preserves semantic integrity by keeping **1 section = 1 chunk** for standard sections and splitting only sections exceeding 3,000 characters along subsection boundaries (`\n`), prepending the section number and title to every chunk. After `grade_documents` identifies relevant chunks, the graph expands them to their complete parent sections from `data/sections.json` so long provisions (e.g., annual leave tiers and provisos in `s.60E`) are never truncated at chunk boundaries.
* **Domain-Specific Jurisdictional Guardrails (`check_scope`):** Explicitly distinguishes queries governed by the **Employment Act 1955** (Peninsular Malaysia and Labuan) from queries about **Sabah and Sarawak** (which fall under separate Labour Ordinances) or out-of-scope topics (e.g., tax, immigration).
* **Interactive Web Interface (`app.py`):** Provides a Streamlit chat UI with session history, curated sample prompts, cached model/vectorstore initialization (`@st.cache_resource`), and expandable execution traces (`status`, graph `path`, and `[s.XX]` citations).
* **Multi-Model Separation of Concerns:** Uses separate LLMs across roles via OpenRouter so no single model grades its own output (configurable in `config.py`):
* **Generator:** `gpt-5-nano`
* **Router / Grader / Grounding Checker:** `google/gemini-2.5-flash-lite`
* **Evaluation Judge:** `meta-llama/llama-3.3-70b-instruct`



---

## Setup & Usage

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency and environment management.

### 1. Install Dependencies

```bash
uv sync

```

### 2. Configure Environment Variables

Create a `.env` file in the project root with your OpenRouter API key:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here

```

### 3. Run the Pipeline & App

```bash
# 1. Extract structured sections from the Employment Act PDF -> data/sections.json
uv run ingest-act

# 2. Chunk sections and build the persisted ChromaDB index -> chroma_db/
uv run build-vectorstore

# 3. Launch the Streamlit web chat interface
uv run streamlit run app.py

# 4. Or query the agent directly from the CLI
uv run employ-law-agent "What is the maximum normal working week?"

# 5. Run the 36-question benchmark comparing Baseline RAG vs. Agentic RAG
uv run eval-agent
# Optional CLI flags: --limit N, --repeat K, --resume

```

---

## Evaluation & Error Analysis

Both the **Baseline RAG** (`retrieve -> generate`) and the **Corrective Agent** were evaluated on a **36-question benchmark** (`eval/questions.csv`) spanning direct statutory lookups, multi-section synthesis, real-world workplace scenarios, ambiguous prompts, and out-of-scope/jurisdictional edge cases:

| Metric | Baseline RAG | Agentic RAG (LangGraph) | Impact |
| --- | --- | --- | --- |
| **Behaviour & Abstention Accuracy** (`behaviour_ok`) | 32/36 (88.9%) | **36/36 (100.0%)** | **+11.1 pp** (perfect routing & abstention discipline) |
| **Out-of-Scope Abstention** (`correct_abstain`) | 6/9 (66.7%) | **9/9 (100.0%)** | **0** missed abstentions (`should_have_abstained`: 3 → **0**) |
| **Unnecessary Refusals** (`over_abstain`) | 1 | **0** | Eliminated false refusals on answerable queries |
| **Strict End-to-End Accuracy** (`correct` + `correct_abstain`) | 26/36 (72.2%) | **28/36 (77.8%)** | **+5.6 pp** overall end-to-end accuracy |
| **Faithfulness** (`faithful`) | 27/29 (93.1%) | **26/27 (96.3%)** | **+3.2 pp** grounding fidelity |
| **Confident Hallucinations** (`wrong_but_confident`) | 4/36 (11.1%) | **2/36 (5.6%)** | **-50% reduction** in confident wrong answers |
| **Retrieval Hit Rate** (`retrieval_hit`) | 25/27 (92.6%) | **25/27 (92.6%)** | Parity on answerable queries |
| **Citation Validity** (`citation_ok`) | 28/29 (96.6%) | **25/27 (92.6%)** | Verified `[s.XX]` statutory references |
| **Average Latency** | 17.0s | 21.2s | +4.2s (+24.7%) multi-step verification overhead |

*(Note: Run `uv run eval-agent` after the full-section expansion update to refresh these benchmark figures.)*

### Key Takeaways

* **Eliminated High-Risk Missed Abstentions (`3 → 0`):** In legal Q&A, answering an out-of-scope question with fabricated statutory guidance is far more costly than refusing. `check_scope` and `grade_documents` caught 100% of out-of-scope and Sabah/Sarawak queries (`9/9`) while avoiding any over-abstentions (`0`).
* **Halved Confident Hallucinations (`4 → 2`):** Combining document relevance grading with post-generation grounding verification raised faithfulness to **96.3%** and cut `wrong_but_confident` responses by **50%**.
* **Controlled Latency Overhead (`+4.2s`):** Multi-step routing, relevance grading, and grounding checks add ~4.2 seconds on average over single-shot RAG—a practical trade-off for compliance and HR guidance workflows where accuracy outweighs sub-second speed.

---

## Limitations & Future Improvements

* **Dense-Only Retrieval Boundary (`25/27` retrieval hit):** Pure dense vector search missed the target section on 2 of 27 answerable queries even after query rewriting. Adding **hybrid search (BM25 lexical + dense embeddings)** would improve recall for exact section numbers and specific statutory terminology (e.g., *"indemnity"*, *"confinement"*).
* **Unindexed Schedules & Subsidiary Regulations:** Statutory coverage (such as employee eligibility thresholds under the **First Schedule** or overtime cap regulations under the **Employment (Limitation of Overtime Work) Regulations**) depends on schedules and subsidiary legislation not yet included in the core Act text.
* **Single-Turn Evaluation & Stateless Chat Turns:** Each Streamlit chat turn currently invokes the graph independently (`thread_id` per query) rather than resolving multi-turn follow-up pronouns (e.g., *"What if they earn RM5,000?"*), and the 36-question benchmark evaluates single-turn queries only.
* **Cold-Start Latency on Cloud Hosting:** On Streamlit Community Cloud, container wake-up requires loading HuggingFace embedding weights into memory before the first query executes.

---

## Disclaimer

This software provides general legal information derived from the text of the Malaysian Employment Act 1955 for educational and portfolio purposes only. It does not constitute formal legal advice; consult the Department of Labour Peninsular Malaysia (JTKSM) or a qualified legal practitioner for specific employment matters.

```

```