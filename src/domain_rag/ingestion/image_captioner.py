from __future__ import annotations

import base64
from pathlib import Path

from langchain_core.messages import HumanMessage

from src.domain_rag.config import AppSettings
from src.domain_rag.llm import get_vision_llm

VISION_PROMPT = """This image is attached from a technical document in our RAG corpus.
Describe it precisely for retrieval: chart axes/units, diagram labels, tables, equations visible,
and how it supports the surrounding technical narrative. Be factual and concise (3-8 sentences).
If the image is decorative or unreadable, say so briefly."""


def _image_to_data_url(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix or "png"
    b64 = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def caption_image(
    image_path: Path,
    settings: AppSettings,
    *,
    document_id: str | None = None,
    surrounding_context: str = "",
) -> str:
    vision = get_vision_llm(settings)
    ctx = (
        f"Document: {document_id}\nContext near figure:\n{surrounding_context[:1500]}\n\n"
        if document_id or surrounding_context
        else ""
    )
    msg = HumanMessage(
        content=[
            {"type": "text", "text": f"{ctx}{VISION_PROMPT}"},
            {"type": "image_url", "image_url": {"url": _image_to_data_url(image_path)}},
        ]
    )
    response = vision.invoke([msg])
    content = response.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content).strip()


def enrich_markdown_with_image_captions(
    markdown_path: Path,
    image_paths: list[Path],
    settings: AppSettings,
    document_id: str,
) -> str:
    text = markdown_path.read_text(encoding="utf-8")
    blocks: list[str] = [text]
    for img in image_paths:
        caption = caption_image(
            img,
            settings,
            document_id=document_id,
            surrounding_context=text,
        )
        blocks.append(
            f"\n\n<!-- image: {img.name} -->\n"
            f"**[Figure {img.stem}]** {caption}\n"
        )
    enriched = "\n".join(blocks)
    markdown_path.write_text(enriched, encoding="utf-8")
    return enriched
