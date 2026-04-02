import warnings
import logging
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

import src.cache as cache
from src.graph import build_graph

app = build_graph()

EMPTY_STATE = {
    "docs": [], "good_docs": [], "verdict": "", "reason": "",
    "strips": [], "kept_strips": [], "refined_context": "",
    "web_query": "", "web_docs": [], "answer": "",
}


def run(question: str) -> dict:
    # ── Cache check ────────────────────────────────────────────────────────────
    cached = cache.get(question)
    if cached:
        print("⚡ [CACHE HIT]")
        return cached

    # ── Run pipeline ───────────────────────────────────────────────────────────
    res = app.invoke({"question": question, **EMPTY_STATE})

    result = {
        "verdict":   res["verdict"],
        "reason":    res["reason"],
        "web_query": res["web_query"],
        "answer":    res["answer"],
    }

    cache.set(question, result)
    return result


if __name__ == "__main__":
    q = "Explain data types in python"
    result = run(q)

    print(f"\nVERDICT  : {result['verdict']}")
    print(f"REASON   : {result['reason']}")
    print(f"WEB_QUERY: {result['web_query']}")
    print(f"\nOUTPUT:\n{result['answer']}")
