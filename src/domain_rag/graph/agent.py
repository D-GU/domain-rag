from __future__ import annotations

from functools import partial

from langgraph.graph import END, StateGraph

from domain_rag.config import AppSettings
from domain_rag.graph.nodes import (
    generate_node,
    grade_documents_node,
    retrieve_node,
    rewrite_query_node,
)
from domain_rag.graph.state import RAGState


def _route_after_grade(state: RAGState, max_rewrites: int) -> str:
    """relevant ИЛИ исчерпан лимит перезапросов -> generate, иначе rewrite."""
    if state.get("grade") == "relevant":
        return "generate"
    if state.get("rewrites", 0) >= max_rewrites:
        return "generate"
    return "rewrite"


def build_modular_rag_graph(settings: AppSettings):
    """Modular / agentic RAG: retrieve → grade → (rewrite loop) → generate."""
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", partial(retrieve_node, settings=settings))
    graph.add_node("grade", partial(grade_documents_node, settings=settings))
    graph.add_node("rewrite", partial(rewrite_query_node, settings=settings))
    graph.add_node("generate", partial(generate_node, settings=settings))

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        partial(_route_after_grade, max_rewrites=settings.rag.max_rewrites),
        {"generate": "generate", "rewrite": "rewrite"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)

    return graph.compile()


def ask(question: str, settings: AppSettings | None = None) -> dict:
    settings = settings or AppSettings.load()
    app = build_modular_rag_graph(settings)
    result = app.invoke({"question": question, "messages": [], "rewrites": 0})
    return {
        "question": question,
        "answer": result.get("answer", ""),
        "context": result.get("context", ""),
        "documents": result.get("documents", []),
        "grade": result.get("grade"),
    }
