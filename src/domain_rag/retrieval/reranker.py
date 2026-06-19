from __future__ import annotations

from domain_rag.clients.reranker import rerank_documents
from domain_rag.config import AppSettings


def rerank(
    query: str,
    documents: list[dict],
    settings: AppSettings,
) -> list[dict]:
    """Удалённый реранкинг. Возвращает top_n документов с полем rerank_score.

    При недоступности эндпоинта clients.rerank_documents возвращает порядок RRF,
    поэтому функция остаётся работоспособной (graceful degradation).
    """
    if not documents:
        return []

    texts = [d["text"] for d in documents]
    ranked = rerank_documents(query, texts, settings)

    top_n = settings.reranker.top_n
    out: list[dict] = []
    for idx, score in ranked[:top_n]:
        if 0 <= idx < len(documents):
            out.append({**documents[idx], "rerank_score": score})
    return out
