import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# ── LLM ────────────────────────────────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ── Thresholds ─────────────────────────────────────────────────────────────────
UPPER_TH = 0.7          # above this → CORRECT
LOWER_TH  = 0.3         # below this → INCORRECT (all must be below)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH   = os.path.join(BASE_DIR, "Documents", "Python-Crash-Course.pdf")
INDEX_DIR  = os.path.join(BASE_DIR, "indexes", "faiss_index")
CACHE_PATH = os.path.join(BASE_DIR, "cache", "query_cache.json")
