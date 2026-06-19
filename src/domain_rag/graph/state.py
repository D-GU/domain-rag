from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class RAGState(TypedDict):
    question: str
    documents: list[dict]
    context: str
    answer: str
    grade: str
    rewrites: int
    messages: Annotated[list, add_messages]
