from pathlib import Path

import typer
from rich.console import Console

from domain_rag.config import get_settings
from domain_rag.indexing.indexer import build_hybrid_index
from domain_rag.ingestion.cleaner import clean_and_persist
from domain_rag.ingestion.converter import (
    convert_document_to_markdown,
    discover_documents,
    strip_html_spans,
)
from domain_rag.rag import answer_question

app = typer.Typer(help="Domain RAG — modular pipeline with Docling and hybrid retrieval")
console = Console()


@app.command()
def ingest(
    skip_clean: bool = typer.Option(False, help="Skip LLM document cleaning (rules only)"),
    force: bool = typer.Option(False, help="Reprocess documents already in data/processed"),
):
    """Convert PDF/DOCX → markdown, then window-clean each document.

    Возобновляемо: уже обработанные (есть в data/processed) пропускаются, сбой одного
    документа не прерывает прогон. Повторный запуск дочистит только недостающие.
    """
    settings = get_settings()
    sources = discover_documents(settings.paths.raw_documents)
    if not sources:
        console.print("[yellow]No documents in data/raw[/yellow]")
        raise typer.Exit(1)

    done = skipped = failed = 0
    for src in sources:
        doc_id = src.stem
        processed_path = settings.paths.processed / f"{doc_id}.md"
        if processed_path.exists() and not force:
            skipped += 1
            continue
        try:
            markdown = convert_document_to_markdown(src, settings.paths.markdown / f"{doc_id}.md")
            rec = {"document_id": doc_id, "markdown": strip_html_spans(markdown)}
            if skip_clean:
                processed_path.write_text(rec["markdown"], encoding="utf-8")
            else:
                clean_and_persist(rec, settings)
            done += 1
            console.print(f"[green]✓[/green] {doc_id}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            console.print(f"[red]✗ {doc_id}[/red]: {type(exc).__name__}: {str(exc)[:140]}")

    console.print(
        f"\n[bold]Ingest:[/bold] обработано {done}, пропущено {skipped}, ошибок {failed}"
    )
    if failed:
        console.print(
            "[yellow]Запусти `ingest` ещё раз — уже готовые пропустятся, недостающие дочистятся.[/yellow]"
        )


@app.command()
def index():
    """Chunk processed markdown (paragraph + metadata) and build Chroma + BM25 indexes."""
    settings = get_settings()
    idx = build_hybrid_index(settings)
    console.print(f"[green]Indexed {idx.size} chunks.[/green]")


@app.command()
def chunks(
    output: Path = typer.Option(Path("data/chunks.html"), help="Путь к HTML-просмотрщику"),
    open_browser: bool = typer.Option(False, "--open", help="Открыть в браузере после генерации"),
):
    """Сгенерировать автономный HTML-просмотрщик всех чанков (поиск + фильтры)."""
    from domain_rag.indexing.chunker import chunk_processed_corpus
    from domain_rag.viewer import build_chunks_html

    settings = get_settings()
    recs = chunk_processed_corpus(settings)
    if not recs:
        console.print("[yellow]Нет чанков. Сначала выполни ingest (data/processed пуст).[/yellow]")
        raise typer.Exit(1)

    out = output if output.is_absolute() else settings.root / output
    path = build_chunks_html(recs, out)
    console.print(f"[green]{len(recs)} чанков →[/green] {path}")
    if open_browser:
        import webbrowser

        webbrowser.open(path.as_uri())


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
