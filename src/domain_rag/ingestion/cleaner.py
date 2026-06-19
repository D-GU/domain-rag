from __future__ import annotations

import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from src.domain_rag.config import AppSettings
from src.domain_rag.llm import get_llm

CLEAN_SYSTEM_PROMPT = """You are a document-cleaning agent for a domain-specific RAG corpus.

Given markdown converted from PDF/DOCX, remove non-informative boilerplate while preserving
all technical/scientific content needed for question answering.

REMOVE (when clearly boilerplate, not part of the technical narrative):
- Document title page blocks and running headers/footers
- Author names, affiliations, emails
- Organization / publisher / journal names used only as metadata
- Generic introductions that only describe paper structure ("In this paper we...")
- Acknowledgements, funding statements, conflict-of-interest blocks
- References / bibliography / literature list sections
- Table-of-contents style lists
- Page numbers, DOI lines, copyright notices
- HTML artifacts like <span ...> tags

KEEP:
- Abstract ONLY if it contains substantive technical claims (otherwise remove)
- All methods, results, equations, tables (as markdown), figure captions, definitions
- Numbered sections with technical content
- In-text citations may be shortened to [ref] but do not delete technical sentences

Output ONLY the cleaned markdown. No commentary."""

REFERENCE_SECTION_RE = re.compile(
    r"(?im)^(#+\s*)?(references|bibliography|literature\s+cited|список\s+литературы|литература)\s*$"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")


def rule_based_preclean(text: str) -> str:
    """Fast deterministic pass before LLM cleaning."""
    text = HTML_TAG_RE.sub("", text)
    text = re.sub(r"<span[^>]*>", "", text, flags=re.IGNORECASE)
    match = REFERENCE_SECTION_RE.search(text)
    if match:
        text = text[: match.start()].rstrip()
    # Drop isolated title-page style lines (ALL CAPS short lines)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) < 80 and stripped.isupper() and len(stripped.split()) <= 8:
            continue
        lines.append(line)
    return "\n".join(lines)


def clean_markdown_with_agent(
    markdown: str,
    settings: AppSettings,
    *,
    document_id: str | None = None,
) -> str:
    llm = get_llm(settings)
    precleaned = rule_based_preclean(markdown)
    doc_hint = f"Document id: {document_id}\n\n" if document_id else ""
    response = llm.invoke(
        [
            SystemMessage(content=CLEAN_SYSTEM_PROMPT),
            HumanMessage(content=f"{doc_hint}{precleaned}"),
        ]
    )
    content = response.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return rule_based_preclean(str(content))


def clean_and_persist(record: dict, settings: AppSettings) -> Path:
    cleaned = clean_markdown_with_agent(
        record["markdown"],
        settings,
        document_id=record.get("document_id"),
    )
    out = settings.paths.processed / f"{record['document_id']}.md"
    out.write_text(cleaned, encoding="utf-8")
    return out
