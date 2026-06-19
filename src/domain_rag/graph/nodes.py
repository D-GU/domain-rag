from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from domain_rag.clients.llm import get_rag_llm
from domain_rag.config import AppSettings
from domain_rag.graph.state import RAGState
from domain_rag.retrieval.hybrid import hybrid_retrieve

GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a domain expert assistant. Answer ONLY from the provided context. "
            "If the context is insufficient, say you do not have enough information. "
            "Respond in the same language as the question.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)

GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade whether retrieved context is sufficient to answer the question. "
            "Reply with exactly one word: relevant or irrelevant.",
        ),
        (
            "human",
            "Question: {question}\n\nContext:\n{context}",
        ),
    ]
)


def retrieve_node(state: RAGState, settings: AppSettings) -> dict:
    docs = hybrid_retrieve(state["question"], settings)
    context = "\n\n---\n\n".join(d["text"] for d in docs)
    return {"documents": docs, "context": context}


def grade_documents_node(state: RAGState, settings: AppSettings) -> dict:
    llm = get_rag_llm(settings)
    chain = GRADER_PROMPT | llm | StrOutputParser()
    grade = chain.invoke(
        {"question": state["question"], "context": state.get("context", "")}
    )
    normalized = grade.strip().lower()
    grade = "irrelevant" if normalized.startswith("irrelevant") else "relevant"
    return {"grade": grade}


def generate_node(state: RAGState, settings: AppSettings) -> dict:
    llm = get_rag_llm(settings)
    chain = GENERATION_PROMPT | llm | StrOutputParser()
    answer = chain.invoke(
        {"context": state.get("context", ""), "question": state["question"]}
    )
    return {
        "answer": answer,
        "messages": [HumanMessage(content=state["question"]), SystemMessage(content=answer)],
    }


def rewrite_query_node(state: RAGState, settings: AppSettings) -> dict:
    llm = get_rag_llm(settings)
    prompt = (
        "Rewrite this question to improve retrieval for a technical document corpus. "
        "Keep the same language. Output only the rewritten question.\n\n"
        f"Question: {state['question']}"
    )
    rewritten = llm.invoke([HumanMessage(content=prompt)]).content
    if isinstance(rewritten, list):
        rewritten = str(rewritten)
    return {
        "question": str(rewritten).strip(),
        "rewrites": state.get("rewrites", 0) + 1,
    }
