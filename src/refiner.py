import re
import warnings
import logging
from typing import List
from pydantic import BaseModel, ConfigDict

from langchain_core.prompts import ChatPromptTemplate

from src.config import llm
from src.state import State

logger = logging.getLogger(__name__)


# ── Sentence decomposer ────────────────────────────────────────────────────────
def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


# ── LLM relevance filter ───────────────────────────────────────────────────────
class KeepOrDrop(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    keep: bool


filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | llm.with_structured_output(KeepOrDrop)


def _filter_internal_docs(question: str, docs) -> tuple[List[str], List[str]]:
    """Sentence-level filtering for internal PDF chunks."""
    context = "\n\n".join(d.page_content for d in docs).strip()
    strips = decompose_to_sentences(context)

    kept: List[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in strips:
            if filter_chain.invoke({"question": question, "sentence": s}).keep:
                kept.append(s)

    logger.info("Internal refiner kept %d / %d sentences", len(kept), len(strips))
    return strips, kept if kept else strips


def _extract_web_content(docs) -> str:
    """
    For web docs, skip sentence filtering entirely.
    Extract just the CONTENT section to pass clean text to the generator.
    """
    parts = []
    for d in docs:
        text = d.page_content
        if "CONTENT:" in text:
            content_part = text.split("CONTENT:", 1)[1].strip()
            parts.append(content_part)
        else:
            parts.append(text.strip())
    return "\n\n".join(parts)


# ── Refine node ────────────────────────────────────────────────────────────────
def refine(state: State) -> State:
    q       = state["question"]
    verdict = state.get("verdict", "")

    strips: List[str] = []
    kept:   List[str] = []

    if verdict == "CORRECT":
        # Internal docs only — apply sentence filtering
        strips, kept = _filter_internal_docs(q, state["good_docs"])
        refined_context = "\n".join(kept).strip()

    elif verdict == "INCORRECT":
        # Web docs only — skip sentence filtering, use raw content
        refined_context = _extract_web_content(state["web_docs"])
        strips = [refined_context]
        kept   = [refined_context]

    else:  # AMBIGUOUS — internal filtered + web raw, merged
        internal_strips, internal_kept = _filter_internal_docs(q, state["good_docs"])
        web_context = _extract_web_content(state["web_docs"])

        strips = internal_strips
        kept   = internal_kept
        refined_context = "\n".join(internal_kept).strip()
        if web_context:
            refined_context = refined_context + "\n\n" + web_context if refined_context else web_context

    logger.info("Refiner final context length: %d chars", len(refined_context))

    return {
        "strips":          strips,
        "kept_strips":     kept,
        "refined_context": refined_context,
    }
