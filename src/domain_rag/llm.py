from __future__ import annotations

from langchain_ollama import ChatOllama

from src.domain_rag.config import AppSettings


def get_llm(settings: AppSettings) -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama.base_url,
        model=settings.ollama.llm_model,
        temperature=settings.rag.temperature,
    )


def get_vision_llm(settings: AppSettings) -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama.base_url,
        model=settings.ollama.vision_model,
        temperature=0.0,
    )
