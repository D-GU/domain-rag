from __future__ import annotations

import re
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

from domain_rag.config import AppSettings

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc"}


def _build_converter() -> DocumentConverter:
    """Конвертер Docling на CPU (MPS на Apple Silicon ломается на float64 в layout-модели)."""
    pipeline_options = PdfPipelineOptions()
    pipeline_options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def convert_document_to_markdown(source: Path, output_md: Path) -> str:
    """Конвертация PDF/DOCX → Markdown (только текст и таблицы, без картинок)."""
    converter = _build_converter()
    result = converter.convert(str(source))
    markdown = result.document.export_to_markdown()

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")
    return markdown


def discover_documents(raw_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def strip_html_spans(text: str) -> str:
    """Удаление остаточных HTML-конструкций (например, <span ...>)."""
    text = re.sub(r"<span[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</span>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return text


def ingest_raw_corpus(settings: AppSettings) -> list[dict]:
    """Конвертация всех PDF/DOCX из data/raw в Markdown."""
    records: list[dict] = []
    for source in discover_documents(settings.paths.raw_documents):
        doc_id = source.stem
        out_md = settings.paths.markdown / f"{doc_id}.md"
        markdown = convert_document_to_markdown(source, out_md)
        records.append(
            {
                "document_id": doc_id,
                "source_path": str(source),
                "markdown_path": str(out_md),
                "markdown": strip_html_spans(markdown),
            }
        )
    return records
