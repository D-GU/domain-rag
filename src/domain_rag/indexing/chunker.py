from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from transformers import AutoTokenizer

from src.domain_rag.config import AppSettings


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict


def _tokenizer_for_chunker(settings: AppSettings):
    return AutoTokenizer.from_pretrained(settings.embeddings.model_id)


def chunk_markdown_file(
    md_path: Path,
    settings: AppSettings,
    *,
    document_id: str | None = None,
) -> list[ChunkRecord]:
    """Chunk via Docling HybridChunker (structure + token limits)."""
    doc_id = document_id or md_path.stem
    converter = DocumentConverter()
    result = converter.convert(str(md_path))
    doc = result.document

    tokenizer = _tokenizer_for_chunker(settings)
    chunker = HybridChunker(
        tokenizer=tokenizer,
        max_tokens=settings.embeddings.chunk_max_tokens,
        merge_peers=settings.embeddings.chunk_merge_peers,
    )

    records: list[ChunkRecord] = []
    for i, chunk in enumerate(chunker.chunk(dl_doc=doc)):
        text = chunker.contextualize(chunk)
        records.append(
            ChunkRecord(
                chunk_id=f"{doc_id}::{i:05d}",
                document_id=doc_id,
                text=text,
                metadata={
                    "document_id": doc_id,
                    "source": str(md_path),
                    "chunk_index": i,
                },
            )
        )
    return records


def chunk_processed_corpus(settings: AppSettings) -> list[ChunkRecord]:
    all_chunks: list[ChunkRecord] = []
    for md in sorted(settings.paths.processed.glob("*.md")):
        all_chunks.extend(chunk_markdown_file(md, settings, document_id=md.stem))
    return all_chunks
