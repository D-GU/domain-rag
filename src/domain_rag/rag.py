from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from domain_rag.clients.llm import get_rag_llm
from domain_rag.config import AppSettings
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


def answer_question(question: str, settings: AppSettings | None = None) -> dict:
    """Линейный RAG: hybrid_retrieve → сборка контекста → генерация (T-pro)."""
    settings = settings or AppSettings.load()
    docs = hybrid_retrieve(question, settings)
    context = "\n\n---\n\n".join(d["text"] for d in docs)
    chain = GENERATION_PROMPT | get_rag_llm(settings) | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return {
        "question": question,
        "answer": answer,
        "context": context,
        "documents": docs,
    }
