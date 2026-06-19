from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from src.domain_rag.config import get_settings
from src.domain_rag.graph.agent import ask
from src.domain_rag.indexing.indexer import build_hybrid_index
from src.domain_rag.ingestion.cleaner import clean_and_persist
from src.domain_rag.ingestion.converter import ingest_raw_corpus
from src.domain_rag.ingestion.image_captioner import enrich_markdown_with_image_captions

app = typer.Typer(help="Domain RAG — modular pipeline with Docling, hybrid retrieval, RAGAS")
console = Console()


@app.command()
def ingest(
    skip_images: bool = typer.Option(False, help="Skip qwen2.5-vl image captioning"),
    skip_clean: bool = typer.Option(False, help="Skip LLM document cleaning"),
):
    """Convert PDF/DOCX → markdown, clean, caption images."""
    settings = get_settings()
    records = ingest_raw_corpus(settings)
    if not records:
        console.print("[yellow]No documents in data/raw[/yellow]")
        raise typer.Exit(1)

    for rec in records:
        console.print(f"Converted: {rec['document_id']}")
        md_path = Path(rec["markdown_path"])

        if not skip_images and rec.get("image_paths"):
            enrich_markdown_with_image_captions(
                md_path,
                [Path(p) for p in rec["image_paths"]],
                settings,
                rec["document_id"],
            )
            console.print(f"  Captions: {len(rec['image_paths'])} images")

        rec["markdown"] = md_path.read_text(encoding="utf-8")
        if skip_clean:
            out = settings.paths.processed / f"{rec['document_id']}.md"
            out.write_text(rec["markdown"], encoding="utf-8")
        else:
            clean_and_persist(rec, settings)
            console.print(f"  Cleaned → {settings.paths.processed / rec['document_id']}.md")

    console.print("[green]Ingest complete.[/green]")


@app.command()
def index():
    """Chunk processed markdown (HybridChunker) and build Chroma + BM25 indexes."""
    settings = get_settings()
    idx = build_hybrid_index(settings)
    console.print(f"[green]Indexed {idx.size} chunks.[/green]")


@app.command()
def query(question: str):
    """Run modular LangGraph RAG on a single question."""
    settings = get_settings()
    result = ask(question, settings)
    console.print("\n[bold]Answer[/bold]")
    console.print(result["answer"])
    console.print("\n[dim]Retrieval grade:[/dim]", result.get("grade"))


@app.command()
def evaluate(
    benchmark: Path | None = typer.Option(None, help="Path to qa_pairs.jsonl"),
    output: Path = typer.Option(
        Path("data/evaluation/ragas_results.csv"),
        help="CSV output path",
    ),
):
    """Evaluate RAG with RAGAS on your QA benchmark."""
    from domain_rag.evaluation.ragas_eval import run_ragas_evaluation

    settings = get_settings()
    df = run_ragas_evaluation(
        settings,
        benchmark_path=benchmark,
        output_csv=output,
    )
    table = Table(title="RAGAS metrics (mean)")
    table.add_column("Metric")
    table.add_column("Score")
    for col in df.columns:
        if col not in ("question", "answer", "contexts", "ground_truth", "reference"):
            try:
                table.add_row(col, f"{df[col].mean():.4f}")
            except (TypeError, ValueError):
                pass
    console.print(table)
    console.print(f"[green]Saved: {output}[/green]")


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
