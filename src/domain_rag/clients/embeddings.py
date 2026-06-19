from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from domain_rag.config import AppSettings


def get_embeddings(settings: AppSettings) -> OpenAIEmbeddings:
    """Эмбеддер text-embedding-3-large через ProxyAPI (OpenAI-совместимый)."""
    return OpenAIEmbeddings(
        model=settings.embeddings.model,
        base_url=settings.embeddings.base_url,
        api_key=settings.embeddings.api_key or "EMPTY",
    )
