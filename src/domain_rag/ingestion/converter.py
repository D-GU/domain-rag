import re
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from src.domain_rag.config import AppSettings


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc"}


def _build_converter() -> DocumentConverter:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale = 2.0
    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = True

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def convert_document_to_markdown(source: Path, output_md: Path) -> tuple[str, list[Path]]:
    """Convert PDF/DOCX to markdown via Docling; export extracted images."""
    converter = _build_converter()
    result = converter.convert(str(source))
    doc = result.document

    output_md.parent.mkdir(parents=True, exist_ok=True)
    markdown = doc.export_to_markdown()
    output_md.write_text(markdown, encoding="utf-8")

    image_paths: list[Path] = []
    images_dir = output_md.parent / f"{output_md.stem}_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    for i, picture in enumerate(getattr(doc, "pictures", []) or []):
        try:
            img_path = images_dir / f"figure_{i:04d}.png"
            picture.get_image(doc).save(img_path)
            image_paths.append(img_path)
        except Exception:
            continue

    return markdown, image_paths


def discover_documents(raw_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def strip_html_spans(text: str) -> str:
    """Remove leftover HTML-like constructs e.g. <span ...>."""
    text = re.sub(r"<span[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</span>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return text


def ingest_raw_corpus(settings: AppSettings) -> list[dict]:
    """Convert all raw PDF/DOCX files to markdown."""
    records: list[dict] = []
    for source in discover_documents(settings.paths.raw_documents):
        doc_id = source.stem
        out_md = settings.paths.markdown / f"{doc_id}.md"
        markdown, images = convert_document_to_markdown(source, out_md)
        records.append(
            {
                "document_id": doc_id,
                "source_path": str(source),
                "markdown_path": str(out_md),
                "markdown": strip_html_spans(markdown),
                "image_paths": [str(p) for p in images],
            }
        )
    return records
