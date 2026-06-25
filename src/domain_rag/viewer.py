from __future__ import annotations

import html
import json
from pathlib import Path

from domain_rag.indexing.chunker import ChunkRecord, _n_tokens

_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chunks viewer — domain-rag</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { font-family: -apple-system, system-ui, "Segoe UI", Roboto, sans-serif;
         margin: 0; background: #0f1115; color: #e6e6e6; }
  header { position: sticky; top: 0; background: #171a21; padding: 14px 20px;
           border-bottom: 1px solid #2a2f3a; z-index: 5; }
  h1 { margin: 0 0 8px; font-size: 16px; font-weight: 600; }
  .stats { font-size: 12px; color: #9aa4b2; margin-bottom: 10px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  input, select { background: #0f1115; color: #e6e6e6; border: 1px solid #2a2f3a;
                  border-radius: 6px; padding: 6px 9px; font-size: 13px; }
  input#q { flex: 1; min-width: 220px; }
  .count { font-size: 12px; color: #9aa4b2; margin-left: auto; }
  main { padding: 16px 20px; max-width: 1100px; margin: 0 auto; }
  .chunk { border: 1px solid #2a2f3a; border-radius: 8px; margin-bottom: 12px;
           background: #141821; overflow: hidden; }
  .chunk .meta { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
                 padding: 9px 12px; background: #1b2029; border-bottom: 1px solid #2a2f3a; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #2a3140;
           color: #cdd6e4; white-space: nowrap; }
  .badge.doc { background: #1f3a2e; color: #8ee0b0; }
  .badge.table { background: #3a2f1f; color: #e0c98e; }
  .badge.list { background: #2f1f3a; color: #cf8ee0; }
  .path { font-size: 12px; color: #8b94a3; flex: 1; min-width: 140px;
          overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  pre { margin: 0; padding: 12px; white-space: pre-wrap; word-wrap: break-word;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px;
        line-height: 1.5; max-height: 320px; overflow: auto; }
  mark { background: #b58900; color: #000; }
  .pager { display: flex; gap: 8px; justify-content: center; align-items: center;
           padding: 16px; }
  button { background: #232a36; color: #e6e6e6; border: 1px solid #2a2f3a;
           border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
  button:disabled { opacity: .4; cursor: default; }
</style>
</head>
<body>
<header>
  <h1>Chunks viewer · domain-rag</h1>
  <div class="stats" id="stats"></div>
  <div class="controls">
    <input id="q" type="search" placeholder="Поиск по тексту и section_path…">
    <select id="doc"><option value="">Все документы</option></select>
    <select id="type">
      <option value="">Все типы</option>
      <option value="paragraph">paragraph</option>
      <option value="table">table</option>
      <option value="list">list</option>
    </select>
    <span class="count" id="count"></span>
  </div>
</header>
<main><div id="list"></div><div class="pager" id="pager"></div></main>
<script>
const CHUNKS = __DATA__;
const PAGE = 50;
let page = 0, filtered = CHUNKS;

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

(function initDocs(){
  const docs = [...new Set(CHUNKS.map(c => c.document_id))].sort();
  for (const d of docs) { const o = document.createElement('option'); o.value=o.textContent=d; $('doc').appendChild(o); }
  const types = CHUNKS.reduce((a,c)=>(a[c.block_type]=(a[c.block_type]||0)+1,a),{});
  $('stats').textContent = `${docs.length} документов · ${CHUNKS.length} чанков · `
    + Object.entries(types).map(([k,v])=>`${k}: ${v}`).join(' · ');
})();

function hl(text, q){ if(!q) return esc(text);
  const re = new RegExp('('+q.replace(/[.*+?^${}()|[\\]\\\\]/g,'\\\\$&')+')','ig');
  return esc(text).replace(new RegExp('('+q.replace(/[.*+?^${}()|[\\]\\\\]/g,'\\\\$&').replace(/[&<>]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[m]))+')','ig'), '<mark>$1</mark>'); }

function apply(){
  const q = $('q').value.trim().toLowerCase();
  const doc = $('doc').value, type = $('type').value;
  filtered = CHUNKS.filter(c =>
    (!doc || c.document_id===doc) && (!type || c.block_type===type) &&
    (!q || c.text.toLowerCase().includes(q) || (c.section_path||'').toLowerCase().includes(q)));
  page = 0; render();
}

function render(){
  const total = filtered.length, pages = Math.max(1, Math.ceil(total/PAGE));
  page = Math.min(page, pages-1);
  const slice = filtered.slice(page*PAGE, page*PAGE+PAGE);
  const q = $('q').value.trim();
  $('count').textContent = `${total} найдено`;
  $('list').innerHTML = slice.map(c => `
    <div class="chunk">
      <div class="meta">
        <span class="badge doc">${esc(c.document_id)}</span>
        <span class="badge ${c.block_type}">${c.block_type}</span>
        <span class="badge">${c.n_tokens} ток · ${c.n_chars} симв</span>
        <span class="path" title="${esc(c.section_path||'')}">${esc(c.section_path||'—')}</span>
        <span class="badge">${esc(c.chunk_id)}</span>
      </div>
      <pre>${hl(c.text, q)}</pre>
    </div>`).join('') || '<p style="color:#9aa4b2">Ничего не найдено.</p>';
  $('pager').innerHTML = '';
  const mk = (label, dis, fn) => { const b=document.createElement('button'); b.textContent=label; b.disabled=dis; b.onclick=fn; return b; };
  $('pager').append(
    mk('‹ Назад', page<=0, ()=>{page--;render();window.scrollTo(0,0);}),
    Object.assign(document.createElement('span'),{textContent:`стр. ${page+1} / ${pages}`,style:'font-size:13px;color:#9aa4b2'}),
    mk('Вперёд ›', page>=pages-1, ()=>{page++;render();window.scrollTo(0,0);}));
}

$('q').addEventListener('input', apply);
$('doc').addEventListener('change', apply);
$('type').addEventListener('change', apply);
render();
</script>
</body>
</html>
"""


def build_chunks_html(chunks: list[ChunkRecord], out_path: Path) -> Path:
    """Сгенерировать автономный HTML-просмотрщик чанков (данные встроены в файл)."""
    data = [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "section_path": c.metadata.get("section_path", ""),
            "block_type": c.metadata.get("block_type", "paragraph"),
            "n_chars": c.metadata.get("n_chars", len(c.text)),
            "n_tokens": _n_tokens(c.text),
            "text": c.text,
        }
        for c in chunks
    ]
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    return out_path
