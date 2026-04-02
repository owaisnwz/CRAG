import warnings
import logging
from typing import List
from pydantic import BaseModel, ConfigDict

from langchain_tavily import TavilySearch
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.config import llm
from src.state import State

logger = logging.getLogger(__name__)


# ── Query rewriter ─────────────────────────────────────────────────────────────
class WebQuery(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    query: str


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a concise web search query (6–14 words).\n"
            "If recency is implied add '(last 30 days)'.\n"
            "Do NOT answer the question.\n"
            "Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

rewrite_chain = rewrite_prompt | llm.with_structured_output(WebQuery)


def rewrite_query_node(state: State) -> State:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = rewrite_chain.invoke({"question": state["question"]})
    logger.info("Rewritten web query: %s", out.query)
    return {"web_query": out.query}


# ── Web search node ────────────────────────────────────────────────────────────
tavily = TavilySearch(max_results=5)


def web_search_node(state: State) -> State:
    q = state.get("web_query") or state["question"]
    raw = tavily.invoke({"query": q})

    # TavilySearch returns a dict with a 'results' key containing the list
    if isinstance(raw, dict):
        items = raw.get("results", [])
    elif isinstance(raw, list):
        items = raw
    else:
        items = []

    logger.info("Tavily raw type: %s, items count: %d", type(raw).__name__, len(items))

    web_docs: List[Document] = []
    for r in items:
        if isinstance(r, dict):
            title   = r.get("title", "")
            url     = r.get("url", "")
            content = r.get("content", "") or r.get("snippet", "")
        else:
            title, url, content = "", "", str(r)

        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        web_docs.append(
            Document(page_content=text, metadata={"url": url, "title": title})
        )

    logger.info("Web search built %d documents", len(web_docs))
    return {"web_docs": web_docs}
