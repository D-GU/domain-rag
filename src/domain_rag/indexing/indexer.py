from __future__ import annotations

import json
import pickle
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.domain_rag.config import AppSettings
from src.domain_rag.indexing.chunker import ChunkRecord, chunk_processed_corpus
from src.domain_rag.indexing.embeddings import get_embedding_model


BM25_META_FILE = "corpus.json"
BM25_MODEL_FILE = "bm25.pkl"


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class HybridIndex:
    def __init__(
        self,
        chroma: Chroma,
        bm25: BM25Okapi,
        corpus_docs: list[dict],
    ):
        self.chroma = chroma
        self.bm25 = bm25
        self.corpus_docs = corpus_docs

    @property
    def size(self) -> int:
        return len(self.corpus_docs)


def build_hybrid_index(
    settings: AppSettings,
    chunks: list[ChunkRecord] | None = None,
) -> HybridIndex:
    chunks = chunks or chunk_processed_corpus(settings)
    if not chunks:
        raise ValueError("No chunks to index. Run ingest + clean first.")

    texts = [c.text for c in chunks]
    metadatas = [{**c.metadata, "chunk_id": c.chunk_id} for c in chunks]
    ids = [c.chunk_id for c in chunks]

    embeddings = get_embedding_model(settings.embeddings.model_id)
    chroma = Chroma(
        collection_name="domain_chunks",
        embedding_function=embeddings,
        persist_directory=str(settings.paths.chroma),
    )
    chroma.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    tokenized = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    corpus_docs = [
        {"chunk_id": c.chunk_id, "document_id": c.document_id, "text": c.text, "metadata": m}
        for c, m in zip(chunks, metadatas)
    ]

    bm25_dir = settings.paths.bm25_index
    bm25_dir.mkdir(parents=True, exist_ok=True)
    with (bm25_dir / BM25_MODEL_FILE).open("wb") as f:
        pickle.dump(bm25, f)
    with (bm25_dir / BM25_META_FILE).open("w", encoding="utf-8") as f:
        json.dump(corpus_docs, f, ensure_ascii=False, indent=2)

    return HybridIndex(chroma=chroma, bm25=bm25, corpus_docs=corpus_docs)


def load_hybrid_index(settings: AppSettings) -> HybridIndex:
    bm25_dir = settings.paths.bm25_index
    meta_path = bm25_dir / BM25_META_FILE
    model_path = bm25_dir / BM25_MODEL_FILE
    if not meta_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"BM25 index missing under {bm25_dir}. Run: domain-rag index"
        )

    with meta_path.open(encoding="utf-8") as f:
        corpus_docs = json.load(f)
    with model_path.open("rb") as f:
        bm25 = pickle.load(f)

    embeddings = get_embedding_model(settings.embeddings.model_id)
    chroma = Chroma(
        collection_name="domain_chunks",
        embedding_function=embeddings,
        persist_directory=str(settings.paths.chroma),
    )
    return HybridIndex(chroma=chroma, bm25=bm25, corpus_docs=corpus_docs)
