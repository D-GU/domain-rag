from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml_config() -> dict[str, Any]:
    root = _project_root()
    config_name = os.getenv("DOMAIN_RAG_CONFIG", "config.yaml")
    paths = [root / "config.local.yaml", root / config_name]
    merged: dict[str, Any] = {}
    for path in paths:
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                merged.update(yaml.safe_load(f) or {})
    return merged


class PathsSettings(BaseSettings):
    raw_documents: Path = Field(default=Path("data/raw"))
    markdown: Path = Field(default=Path("data/markdown"))
    processed: Path = Field(default=Path("data/processed"))
    images: Path = Field(default=Path("data/images"))
    chroma: Path = Field(default=Path("data/chroma"))
    bm25_index: Path = Field(default=Path("data/bm25"))
    benchmark: Path = Field(default=Path("data/benchmark/qa_pairs.jsonl"))

    def resolve_all(self, root: Path) -> PathsSettings:
        return PathsSettings(
            raw_documents=(root / self.raw_documents).resolve(),
            markdown=(root / self.markdown).resolve(),
            processed=(root / self.processed).resolve(),
            images=(root / self.images).resolve(),
            chroma=(root / self.chroma).resolve(),
            bm25_index=(root / self.bm25_index).resolve(),
            benchmark=(root / self.benchmark).resolve(),
        )


class OllamaSettings(BaseSettings):
    base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:8b"
    vision_model: str = "qwen2.5-vl:7b"


class EmbeddingsSettings(BaseSettings):
    model_id: str = "intfloat/multilingual-e5-base"
    chunk_max_tokens: int = 512
    chunk_merge_peers: bool = True


class RetrievalSettings(BaseSettings):
    dense_k: int = 20
    bm25_k: int = 20
    hybrid_top_k: int = 15
    rrf_k: int = 60


class RerankerSettings(BaseSettings):
    model_id: str = "BAAI/bge-reranker-v2-m3"
    top_n: int = 5


class RagSettings(BaseSettings):
    temperature: float = 0.1


class EvaluationSettings(BaseSettings):
    metrics: list[str] = Field(
        default_factory=lambda: [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ]
    )


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOMAIN_RAG_", extra="ignore")

    root: Path = Field(default_factory=_project_root)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    embeddings: EmbeddingsSettings = Field(default_factory=EmbeddingsSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    rag: RagSettings = Field(default_factory=RagSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)

    @classmethod
    def load(cls) -> AppSettings:
        raw = load_yaml_config()
        base = os.getenv("OLLAMA_BASE_URL")
        if base:
            raw.setdefault("ollama", {})["base_url"] = base

        settings = cls.model_validate(raw)
        settings.root = _project_root()
        settings.paths = settings.paths.resolve_all(settings.root)
        for p in (
            settings.paths.raw_documents,
            settings.paths.markdown,
            settings.paths.processed,
            settings.paths.images,
            settings.paths.chroma,
            settings.paths.bm25_index,
            settings.paths.benchmark.parent,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return settings


def get_settings() -> AppSettings:
    return AppSettings.load()
