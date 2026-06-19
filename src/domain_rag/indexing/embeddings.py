from __future__ import annotations

from functools import lru_cache

from langchain_community.embeddings import HuggingFaceEmbeddings

from src.domain_rag.config import AppSettings


@lru_cache(maxsize=1)
def get_embedding_model(model_id: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_id,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_query(settings: AppSettings, query: str) -> list[float]:
    model = get_embedding_model(settings.embeddings.model_id)
    # E5 models expect "query: " / "passage: " prefixes
    return model.embed_query(f"query: {query}")


def embed_passages(settings: AppSettings, texts: list[str]) -> list[list[float]]:
    model = get_embedding_model(settings.embeddings.model_id)
    return model.embed_documents([f"passage: {t}" for t in texts])
