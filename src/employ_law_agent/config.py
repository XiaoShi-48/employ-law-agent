from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CHROMA_DIR = ROOT_DIR / "chroma_db"
EVAL_DIR = ROOT_DIR / "eval"

PDF_PATH = DATA_DIR / "employment-act-1955.pdf"
SECTIONS_PATH = DATA_DIR / "sections.json"
COLLECTION_NAME = "employment_act"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

GENERATOR_MODEL = "gpt-5-nano"
CHECKER_MODEL = "google/gemini-2.5-flash-lite"
JUDGE_MODEL = "meta-llama/llama-3.3-70b-instruct"

TOP_K = 5
MAX_REWRITES = 1
MAX_REGENS = 1
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
MAX_CHUNK_CHARS = 2000
SOURCE_LABEL = "Employment Act 1955 (Act 265)"
VERSION_DATE = "2023-08-01" 
QUESTIONS_PATH = EVAL_DIR / "questions_v2.csv"
RESULTS_PATH = EVAL_DIR / "results_v2.csv"