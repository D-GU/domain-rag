from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from domain_rag.clients.llm import get_cleaner_llm
from domain_rag.config import AppSettings

logger = logging.getLogger(__name__)

CLEAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You clean text extracted from PDFs/DOCX for a domain-specific RAG corpus. "
            "Keep the meaning unchanged. Do NOT translate. Do NOT add new facts.\n"
            "Fix typical PDF-mining artifacts:\n"
            "- missing spaces between words and hyphenation broken across line breaks\n"
            "- hard line breaks inside sentences\n"
            "- repeated running headers/footers, page numbers, DOI/copyright lines\n"
            "- duplicated whitespace and leftover HTML tags\n"
            "PRESERVE Markdown structure: headings (#, ##, ...), tables, lists, figure captions, "
            "equations, symbols, chemical formulas and units stay intact.\n"
            "Remove obvious boilerplate (author affiliations, acknowledgements, references list) "
            "only when clearly not part of the technical narrative.\n"
            "Return ONLY the cleaned Markdown, no commentary.",
        ),
        (
            "human",
            "PRECEDING CONTEXT (read-only, do NOT include in your output):\n{context}\n\n"
            "CLEAN THIS WINDOW (part {part_idx}/{part_total}):\n\n{text}",
        ),
    ]
)

REFERENCE_SECTION_RE = re.compile(
    r"(?im)^(#+\s*)?(references|bibliography|literature\s+cited)\s*$"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
PARA_SPLIT_RE = re.compile(r"\n\s*\n")


@dataclass
class Window:
    i: int
    text: str
    context: str  # хвост предыдущего окна, read-only контекст


def rule_based_preclean(text: str) -> str:
    """Быстрый детерминированный проход до LLM-очистки."""
    text = HTML_TAG_RE.sub("", text)
    match = REFERENCE_SECTION_RE.search(text)
    if match:
        text = text[: match.start()].rstrip()
    # Срез коротких ALL-CAPS строк титульной страницы, но НЕ markdown-заголовков
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            lines.append(line)
            continue
        if len(stripped) < 80 and stripped.isupper() and len(stripped.split()) <= 8:
            continue
        lines.append(line)
    return "\n".join(lines)


def make_windows(text: str, window_size: int = 6000, overlap: int = 800) -> list[Window]:
    """Окна по границам абзацев (не рвём слова). overlap — read-only контекст с прошлого окна."""
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must be >= 0 and < window_size")

    paragraphs = [p for p in PARA_SPLIT_RE.split(text or "") if p.strip()]
    windows: list[Window] = []
    block: list[str] = []
    block_len = 0
    prev_text = ""

    def flush() -> None:
        nonlocal block, block_len, prev_text
        if not block:
            return
        win_text = "\n\n".join(block)
        windows.append(
            Window(i=len(windows), text=win_text, context=prev_text[-overlap:] if overlap else "")
        )
        prev_text = win_text
        block = []
        block_len = 0

    for para in paragraphs:
        if block and block_len + len(para) > window_size:
            flush()
        block.append(para)
        block_len += len(para) + 2
    flush()
    return windows


def clean_markdown_with_agent(
    markdown: str,
    settings: AppSettings,
    *,
    document_id: str | None = None,
) -> str:
    """Оконная очистка через gpt-5.4-nano (ProxyAPI). Без перевода."""
    precleaned = rule_based_preclean(markdown)
    windows = make_windows(
        precleaned,
        window_size=settings.cleaner.window_size,
        overlap=settings.cleaner.overlap,
    )
    if not windows:
        return precleaned

    chain = CLEAN_PROMPT | get_cleaner_llm(settings) | StrOutputParser()
    total = len(windows)
    cleaned_parts: list[str] = []
    for w in windows:
        cleaned = chain.invoke(
            {
                "context": w.context,
                "part_idx": w.i + 1,
                "part_total": total,
                "text": w.text,
            }
        ).strip()
        cleaned_parts.append(cleaned)

    logger.info("Cleaned %s: %d window(s)", document_id or "document", total)
    return rule_based_preclean("\n\n".join(cleaned_parts))


def clean_and_persist(record: dict, settings: AppSettings) -> Path:
    cleaned = clean_markdown_with_agent(
        record["markdown"],
        settings,
        document_id=record.get("document_id"),
    )
    out = settings.paths.processed / f"{record['document_id']}.md"
    out.write_text(cleaned, encoding="utf-8")
    return out
