from __future__ import annotations

from langchain_openai import ChatOpenAI

from domain_rag.config import AppSettings


def _v1(base_url: str) -> str:
    """OpenAI-совместимый путь /v1 (сервер на BASE_URL отдаёт /v1/chat/completions)."""
    base = base_url.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


# Удалённые эндпоинты периодически отдают транзиентные сбои (5xx / connection
# reset). Клиент OpenAI сам делает экспоненциальный бэкофф на таких ошибках —
# поднимаем число попыток и таймаут, чтобы один сбой не валил весь прогон.
_MAX_RETRIES = 6
_TIMEOUT = 120.0


def get_rag_llm(settings: AppSettings) -> ChatOpenAI:
    """Базовая LLM RAG-графа: T-pro на BASE_URL, авторизация Bearer."""
    return ChatOpenAI(
        model=settings.llm.model,
        base_url=_v1(settings.llm.base_url),
        api_key=settings.llm.bearer_token or "EMPTY",
        temperature=settings.llm.temperature,
        max_retries=_MAX_RETRIES,
        timeout=_TIMEOUT,
    )


def get_cleaner_llm(settings: AppSettings) -> ChatOpenAI:
    """LLM для оконной очистки текста: gpt-5.4-nano через ProxyAPI."""
    return ChatOpenAI(
        model=settings.cleaner.model,
        base_url=settings.cleaner.base_url,
        api_key=settings.cleaner.api_key or "EMPTY",
        temperature=settings.cleaner.temperature,
        max_retries=_MAX_RETRIES,
        timeout=_TIMEOUT,
    )
