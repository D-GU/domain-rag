from __future__ import annotations

from collections import defaultdict

from langchain_core.documents import Document

from src.domain_rag.config import AppSettings
from src.domain_rag.indexing.indexer import HybridIndex, load_hybrid_index
from src.domain_rag.retrieval.reranker import rerank


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def dense_search(index: HybridIndex, query: str, k: int) -> list[dict]:
    docs: list[Document] = index.chroma.similarity_search(query, k=k)
    results: list[dict] = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id") or doc.metadata.get("id")
        results.append(
            {
                "chunk_id": chunk_id,
                "text": doc.page_content,
                "metadata": doc.metadata,
                "source": "dense",
            }
        )
    return results


def bm25_search(index: HybridIndex, query: str, k: int) -> list[dict]:
    tokens = _tokenize(query)
    scores = index.bm25.get_scores(tokens)
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    results: list[dict] = []
    for i in ranked_idx:
        if scores[i] <= 0:
            continue
        row = index.corpus_docs[i]
        results.append(
            {
                "chunk_id": row["chunk_id"],
                "text": row["text"],
                "metadata": row.get("metadata", {}),
                "bm25_score": float(scores[i]),
                "source": "bm25",
            }
        )
    return results


def hybrid_retrieve(
    query: str,
    settings: AppSettings,
    index: HybridIndex | None = None,
) -> list[dict]:
    index = index or load_hybrid_index(settings)
    dense_hits = dense_search(index, query, settings.retrieval.dense_k)
    sparse_hits = bm25_search(index, query, settings.retrieval.bm25_k)

    dense_ids = [h["chunk_id"] for h in dense_hits if h.get("chunk_id")]
    sparse_ids = [h["chunk_id"] for h in sparse_hits if h.get("chunk_id")]
    fused = reciprocal_rank_fusion(
        [dense_ids, sparse_ids],
        k=settings.retrieval.rrf_k,
    )[: settings.retrieval.hybrid_top_k]

    by_id: dict[str, dict] = {}
    for hit in dense_hits + sparse_hits:
        cid = hit.get("chunk_id")
        if cid and cid not in by_id:
            by_id[cid] = hit

    merged = [by_id[cid] for cid, _ in fused if cid in by_id]
    return rerank(query, merged, settings)
