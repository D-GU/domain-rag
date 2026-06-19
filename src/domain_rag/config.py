from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml_config() -> dict[str, Any]:
    """Несекретные настройки из config.yaml (+ config.local.yaml поверх)."""
    root = _project_root()
    config_name = os.getenv("DOMAIN_RAG_CONFIG", "config.yaml")
    paths = [root / config_name, root / "config.local.yaml"]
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
    chroma: Path = Field(default=Path("data/chroma"))
    bm25_index: Path = Field(default=Path("data/bm25"))
    benchmark: Path = Field(default=Path("data/benchmark/qa_pairs.jsonl"))

    def resolve_all(self, root: Path) -> PathsSettings:
        return PathsSettings(
            raw_documents=(root / self.raw_documents).resolve(),
            markdown=(root / self.markdown).resolve(),
            processed=(root / self.processed).resolve(),
            chroma=(root / self.chroma).resolve(),
            bm25_index=(root / self.bm25_index).resolve(),
            benchmark=(root / self.benchmark).resolve(),
        )


class LLMSettings(BaseSettings):
    """Базовая LLM RAG-графа (T-pro), OpenAI-совместимый эндпоинт + Bearer."""

    model: str = "T-pro-it-2.1-Q4_K_M"
    base_url: str = "http://localhost:8080"
    bearer_token: str = ""
    temperature: float = 0.1


class CleanerSettings(BaseSettings):
    """LLM очистки текста (gpt-5.4-nano, ProxyAPI) + параметры оконной чистки."""

    model: str = "gpt-5.4-nano"
    api_key: str = ""
    base_url: str = "https://api.proxyapi.ru/openai/v1"
    temperature: float = 0.0
    window_size: int = 6000
    overlap: int = 800


class EmbeddingsSettings(BaseSettings):
    """Эмбеддер text-embedding-3-large через ProxyAPI."""

    model: str = "text-embedding-3-large"
    api_key: str = ""
    base_url: str = "https://api.proxyapi.ru/openai/v1"


class ChunkingSettings(BaseSettings):
    """Чанкинг по абзацам с метаданными Markdown."""

    max_tokens: int = 512
    min_chars: int = 200


class RetrievalSettings(BaseSettings):
    dense_k: int = 20
    bm25_k: int = 20
    hybrid_top_k: int = 15
    rrf_k: int = 60


class RerankerSettings(BaseSettings):
    url: str = ""
    bearer_token: str = ""
    top_n: int = 5


class RagSettings(BaseSettings):
    temperature: float = 0.1
    max_rewrites: int = 1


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
    llm: LLMSettings = Field(default_factory=LLMSettings)
    cleaner: CleanerSettings = Field(default_factory=CleanerSettings)
    embeddings: EmbeddingsSettings = Field(default_factory=EmbeddingsSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    rag: RagSettings = Field(default_factory=RagSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)

    @classmethod
    def load(cls) -> AppSettings:
        load_dotenv(_project_root() / ".env")
        raw = load_yaml_config()

        settings = cls.model_validate(raw)
        settings.root = _project_root()
        settings.paths = settings.paths.resolve_all(settings.root)
        settings._apply_env_overrides()

        for p in (
            settings.paths.raw_documents,
            settings.paths.markdown,
            settings.paths.processed,
            settings.paths.chroma,
            settings.paths.bm25_index,
            settings.paths.benchmark.parent,
        ):
            p.mkdir(parents=True, exist_ok=True)
        return settings

    def _apply_env_overrides(self) -> None:
        """Секреты и эндпоинты задаются только через окружение/.env (env побеждает)."""
        env = os.environ

        # Базовая LLM (T-pro) + общий Bearer
        if v := env.get("MODEL"):
            self.llm.model = v
        if v := env.get("BASE_URL"):
            self.llm.base_url = v
        if v := env.get("BEARER_TOKEN"):
            self.llm.bearer_token = v
            self.reranker.bearer_token = v

        # Реранкер
        if v := env.get("RERANKER_URL"):
            self.reranker.url = v

        # ProxyAPI: общие креды для эмбеддера и чистки
        proxy_key = env.get("EMBED_OPENAI_API_KEY")
        proxy_base = env.get("EMBED_OPENAI_BASE_URL")
        if proxy_key:
            self.embeddings.api_key = proxy_key
            self.cleaner.api_key = proxy_key
        if proxy_base:
            self.embeddings.base_url = proxy_base
            self.cleaner.base_url = proxy_base
        if v := env.get("EMBED_OPENAI_MODEL"):
            self.embeddings.model = v
        if v := env.get("CLEAN_OPENAI_MODEL"):
            self.cleaner.model = v


def get_settings() -> AppSettings:
    return AppSettings.load()
