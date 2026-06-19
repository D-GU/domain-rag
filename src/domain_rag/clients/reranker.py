from __future__ import annotations

import logging

import httpx

from domain_rag.config import AppSettings

logger = logging.getLogger(__name__)


def rerank_documents(
    query: str,
    documents: list[str],
    settings: AppSettings,
) -> list[tuple[int, float]]:
    """Удалённый реранкинг через POST {url}.

    Возвращает список (index, score), отсортированный по убыванию релевантности,
    где index — позиция документа во входном списке.

    Контракт (Jina/infinity-совместимый, уточняется первым live-запросом):
        request : {"model", "query", "documents": [...], "top_n"}
        response: {"results": [{"index", "relevance_score"}, ...]}

    При недоступности эндпоинта — graceful fallback: исходный порядок (порядок RRF).
    """
    if not documents:
        return []

    url = settings.reranker.url
    if not url:
        logger.warning("RERANKER_URL не задан; используется порядок RRF без реранка")
        return [(i, 0.0) for i in range(len(documents))]

    headers = {"Content-Type": "application/json"}
    if settings.reranker.bearer_token:
        headers["Authorization"] = f"Bearer {settings.reranker.bearer_token}"

    payload = {
        "model": settings.llm.model,
        "query": query,
        "documents": documents,
        "top_n": settings.reranker.top_n,
    }

    try:
        resp = httpx.post(url, json=payload, headers=headers, timeout=60.0)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", data) if isinstance(data, dict) else data

        ranked: list[tuple[int, float]] = []
        for r in results:
            idx = r.get("index")
            score = r.get("relevance_score", r.get("score", 0.0))
            if idx is not None:
                ranked.append((int(idx), float(score)))

        if ranked:
            ranked.sort(key=lambda x: x[1], reverse=True)
            return ranked
        logger.warning("Реранкер вернул пустой/неожиданный ответ; fallback к порядку RRF")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Реранкер недоступен (%s); fallback к порядку RRF", exc)

    return [(i, 0.0) for i in range(len(documents))]
