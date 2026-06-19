# Domain RAG

Modular **agentic RAG** pipeline for a specific technical domain, built with:

| Layer | Choice |
|--------|--------|
| Orchestration | **LangGraph** (retrieve → grade → rewrite loop → generate) |
| Conversion / chunking | **Docling** (PDF/DOCX → MD, **HybridChunker**) |
| LLM | **qwen3:8b** (Ollama) |
| Vision (figures) | **qwen2.5-vl:7b** (Ollama) |
| Vector store | **ChromaDB** |
| Retrieval | **Hybrid** dense (E5) + **BM25**, fused with **RRF** |
| Reranker | Local **cross-encoder** (`BAAI/bge-reranker-v2-m3`) |
| Evaluation | **RAGAS** on your `qa_pairs.jsonl` benchmark |

## Architecture

```mermaid
flowchart TB
    subgraph ingest [Ingestion agents]
        A[PDF/DOCX] --> B[Docling → Markdown]
        B --> C[Clean agent qwen3]
        B --> D[VL captions qwen2.5-vl]
        D --> C
    end
    subgraph index [Indexing]
        C --> E[HybridChunker]
        E --> F[Chroma dense]
        E --> G[BM25 sparse]
    end
    subgraph rag [LangGraph modular RAG]
        Q[Question] --> R[Hybrid retrieve + rerank]
        R --> GR[Grade context]
        GR -->|irrelevant| RW[Rewrite query]
        RW --> R
        GR -->|relevant| GEN[Generate qwen3]
    end
    F --> R
    G --> R
```

## Quick start

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) with models pulled:

```bash
ollama pull qwen3:8b
ollama pull qwen2.5-vl:7b
```

### 2. Install

```bash
cd /Users/forest/Developer/domain-rag
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

First run downloads embedding + reranker weights (~1–2 GB).

### 3. Add documents and benchmark

```bash
# Put PDF/DOCX files here
cp /path/to/your/*.pdf data/raw/

# Your QA benchmark (JSONL, one object per line)
cp ~/qa_pairs.jsonl data/benchmark/qa_pairs.jsonl
```

Benchmark format (matches your existing file):

```json
{
  "document_id": "my_paper",
  "question": "...",
  "ground_truth": "...",
  "reference_contexts": ["..."]
}
```

### 4. Run pipeline

```bash
# Convert, clean, caption images, chunk, index
domain-rag ingest
domain-rag index

# Single question
domain-rag query "В чем заключается основное экономическое преимущество электродиализа?"

# RAGAS evaluation (runs RAG on every benchmark question)
domain-rag evaluate --benchmark data/benchmark/qa_pairs.jsonl
```

Or one shot:

```bash
domain-rag pipeline --question "Your test question"
```

## Configuration

Edit `config.yaml` or create `config.local.yaml` to override paths, models, and retrieval sizes:

- `embeddings.model_id` — align with HybridChunker tokenizer
- `retrieval.dense_k` / `bm25_k` / `hybrid_top_k`
- `reranker.top_n` — chunks passed to the generator
- `ollama.*` — base URL and model names

## Project layout

```
src/domain_rag/
  ingestion/     # Docling convert, clean agent, VL captions
  indexing/      # HybridChunker, Chroma, BM25 persistence
  retrieval/     # RRF hybrid + cross-encoder rerank
  graph/         # LangGraph modular RAG
  evaluation/    # RAGAS runner
  cli.py         # Typer commands
```

## Notes

- **Cleaning** uses `qwen3:8b` plus rule-based stripping (references section, HTML spans, title-page heuristics).
- **Images** are exported by Docling; each is sent to `qwen2.5-vl:7b` with document context and appended as markdown figure blocks.
- **Hybrid retrieval** merges dense + BM25 rankings with reciprocal rank fusion, then reranks with a local cross-encoder before generation.
- **Agentic loop**: if retrieved context is graded irrelevant, the query is rewritten and retrieval repeats once per graph edge (rewrite → retrieve).

## Optional: faster ingest

```bash
domain-rag ingest --skip-images    # no VL calls
domain-rag ingest --skip-clean     # rules only, copy markdown
```
