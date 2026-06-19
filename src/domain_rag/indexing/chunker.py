from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from domain_rag.config import AppSettings

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s+")

_ENC = tiktoken.get_encoding("cl100k_base")  # токенизатор text-embedding-3-large


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict


@dataclass
class _Block:
    text: str
    block_type: str
    section_title: str
    section_path: str


def _n_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _classify(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "paragraph"
    pipes = sum(1 for ln in lines if "|" in ln)
    if pipes >= 2 and any(set(ln.strip()) <= set("|-: ") for ln in lines):
        return "table"
    if all(_LIST_RE.match(ln) for ln in lines):
        return "list"
    return "paragraph"


def _split_blocks(md: str) -> list[_Block]:
    """Разбивка Markdown на блоки с ведением стека заголовков."""
    stack: list[tuple[int, str]] = []  # (уровень, заголовок)
    blocks: list[_Block] = []
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        buf = []
        if not text:
            return
        title = stack[-1][1] if stack else ""
        path = " > ".join(t for _, t in stack)
        blocks.append(_Block(text, _classify(text), title, path))

    for line in md.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
        elif line.strip() == "":
            flush()
        else:
            buf.append(line)
    flush()
    return blocks


def _split_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Режет крупный блок по границам предложений, не превышая max_tokens."""
    if _n_tokens(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for sent in _SENT_SPLIT_RE.split(text):
        st = _n_tokens(sent)
        if cur and cur_tok + st > max_tokens:
            pieces.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(sent)
        cur_tok += st
    if cur:
        pieces.append(" ".join(cur))
    return pieces or [text]


def _assemble(
    blocks: list[_Block],
    doc_id: str,
    source: str,
    settings: AppSettings,
) -> list[ChunkRecord]:
    min_chars = settings.chunking.min_chars
    max_tokens = settings.chunking.max_tokens

    # Склейка мелких соседних текстовых блоков в пределах одной секции
    merged: list[_Block] = []
    cur: _Block | None = None
    for b in blocks:
        if b.block_type == "table":
            if cur:
                merged.append(cur)
                cur = None
            merged.append(b)
            continue
        if cur and cur.section_path == b.section_path and len(cur.text) < min_chars:
            cur = _Block(
                f"{cur.text}\n\n{b.text}", "paragraph", cur.section_title, cur.section_path
            )
        else:
            if cur:
                merged.append(cur)
            cur = b
    if cur:
        merged.append(cur)

    # Эмиссия чанков (крупные режутся по предложениям)
    records: list[ChunkRecord] = []
    idx = 0
    for b in merged:
        for piece in _split_by_tokens(b.text, max_tokens):
            records.append(
                ChunkRecord(
                    chunk_id=f"{doc_id}::{idx:05d}",
                    document_id=doc_id,
                    text=piece,
                    metadata={
                        "document_id": doc_id,
                        "source": source,
                        "section_title": b.section_title,
                        "section_path": b.section_path,
                        "block_type": b.block_type,
                        "chunk_index": idx,
                        "n_chars": len(piece),
                    },
                )
            )
            idx += 1
    return records


def chunk_markdown_file(
    md_path: Path,
    settings: AppSettings,
    *,
    document_id: str | None = None,
) -> list[ChunkRecord]:
    """Чанкинг очищенного Markdown по абзацам с метаданными из структуры документа."""
    doc_id = document_id or md_path.stem
    md = md_path.read_text(encoding="utf-8")
    blocks = _split_blocks(md)
    return _assemble(blocks, doc_id, str(md_path), settings)


def chunk_processed_corpus(settings: AppSettings) -> list[ChunkRecord]:
    all_chunks: list[ChunkRecord] = []
    for md in sorted(settings.paths.processed.glob("*.md")):
        all_chunks.extend(chunk_markdown_file(md, settings, document_id=md.stem))
    return all_chunks
