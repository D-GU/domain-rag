from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.domain_rag.config import AppSettings


@lru_cache(maxsize=2)
def get_cross_encoder(model_id: str) -> CrossEncoder:
    return CrossEncoder(model_id, max_length=512)


def rerank(
    query: str,
    documents: list[dict],
    settings: AppSettings,
) -> list[dict]:
    if not documents:
        return []
    model = get_cross_encoder(settings.reranker.model_id)
    pairs = [(query, d["text"]) for d in documents]
    scores = model.predict(pairs)
    ranked = sorted(
        zip(documents, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )
    top_n = settings.reranker.top_n
    return [{**doc, "rerank_score": float(score)} for doc, score in ranked[:top_n]]
