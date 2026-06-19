from __future__ import annotations

from domain_rag.clients.llm import get_cleaner_llm, get_rag_llm
from domain_rag.config import AppSettings

__all__ = ["get_llm", "get_cleaner_llm", "get_rag_llm"]


def get_llm(settings: AppSettings):
    """Базовая LLM RAG-графа. Обёртка над clients.llm.get_rag_llm.

    Совместимость: узлы графа и оценка импортируют get_llm до их рефакторинга (C12/C13).
    """
    return get_rag_llm(settings)


def get_vision_llm(settings: AppSettings):
    """Удалён вместе с image_captioner (C6): удалённый стек текстовый."""
    raise NotImplementedError("vision отключён: удалённый стек текстовый")
