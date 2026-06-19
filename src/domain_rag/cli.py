import typer
from rich.console import Console

from domain_rag.config import get_settings
from domain_rag.indexing.indexer import build_hybrid_index
from domain_rag.rag import answer_question
from domain_rag.ingestion.cleaner import clean_and_persist
from domain_rag.ingestion.converter import ingest_raw_corpus

app = typer.Typer(help="Domain RAG — modular pipeline with Docling and hybrid retrieval")
console = Console()


@app.command()
def ingest(
    skip_clean: bool = typer.Option(False, help="Skip LLM document cleaning (rules only)"),
):
    """Convert PDF/DOCX → markdown, then window-clean each document."""
    settings = get_settings()
    records = ingest_raw_corpus(settings)
    if not records:
        console.print("[yellow]No documents in data/raw[/yellow]")
        raise typer.Exit(1)

    for rec in records:
        console.print(f"Converted: {rec['document_id']}")
        if skip_clean:
            out = settings.paths.processed / f"{rec['document_id']}.md"
            out.write_text(rec["markdown"], encoding="utf-8")
        else:
            clean_and_persist(rec, settings)
            console.print(f"  Cleaned → {settings.paths.processed / rec['document_id']}.md")

    console.print("[green]Ingest complete.[/green]")


@app.command()
def index():
    """Chunk processed markdown (paragraph + metadata) and build Chroma + BM25 indexes."""
    settings = get_settings()
    idx = build_hybrid_index(settings)
    console.print(f"[green]Indexed {idx.size} chunks.[/green]")


@app.command()
def query(question: str):
    """Run linear RAG (hybrid retrieve → rerank → generate) on a single question."""
    settings = get_settings()
    result = answer_question(question, settings)
    console.print("\n[bold]Answer[/bold]")
    console.print(result["answer"])
    console.print(f"\n[dim]Sources: {len(result['documents'])} chunks[/dim]")


@app.command()
def pipeline(
    question: str | None = typer.Option(None, help="Optional test query after indexing"),
):
    """Full pipeline: ingest → index → optional query."""
    ingest()
    index()
    if question:
        query(question)


if __name__ == "__main__":
    app()
