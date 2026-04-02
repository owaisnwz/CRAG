import logging
from langgraph.graph import StateGraph, START, END

from src.state import State
from src.retriever import build_retriever
from src.evaluator import eval_each_doc_node
from src.refiner import refine
from src.web_search import rewrite_query_node, web_search_node
from src.generator import generate

logger = logging.getLogger(__name__)

# Build retriever once at import time (loads from disk if index exists)
retriever = build_retriever()


def retrieve_node(state: State) -> State:
    return {"docs": retriever.invoke(state["question"])}


def route_after_eval(state: State) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    return "rewrite_query"


def build_graph():
    g = StateGraph(State)

    g.add_node("retrieve",      retrieve_node)
    g.add_node("eval_each_doc", eval_each_doc_node)
    g.add_node("rewrite_query", rewrite_query_node)
    g.add_node("web_search",    web_search_node)
    g.add_node("refine",        refine)
    g.add_node("generate",      generate)

    g.add_edge(START,           "retrieve")
    g.add_edge("retrieve",      "eval_each_doc")

    g.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {"refine": "refine", "rewrite_query": "rewrite_query"},
    )

    g.add_edge("rewrite_query", "web_search")
    g.add_edge("web_search",    "refine")
    g.add_edge("refine",        "generate")
    g.add_edge("generate",      END)

    return g.compile()
