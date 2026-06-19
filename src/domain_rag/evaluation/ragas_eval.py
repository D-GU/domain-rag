from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from domain_rag.clients.embeddings import get_embeddings
from domain_rag.clients.llm import get_rag_llm
from domain_rag.config import AppSettings
from domain_rag.graph.agent import ask

METRIC_MAP = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
}


def load_benchmark(path: Path) -> list[dict]:
    """Поддерживает оба формата: JSON-массив (pretty-printed) и построчный JSONL."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw[0] == "[":
        data = json.loads(raw)
        return data if isinstance(data, list) else [data]
    rows: list[dict] = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def benchmark_to_ragas_dataset(rows: list[dict], settings: AppSettings) -> Dataset:
    """Run the RAG pipeline on each benchmark question and build a RAGAS dataset."""
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []
    reference_contexts: list[list[str]] = []

    for row in rows:
        q = row["question"]
        result = ask(q, settings)
        questions.append(q)
        answers.append(result["answer"])
        ctx = result.get("context", "")
        contexts.append([ctx] if ctx else [])
        ground_truths.append(row.get("ground_truth", ""))
        ref = row.get("reference_contexts") or []
        reference_contexts.append(ref if isinstance(ref, list) else [str(ref)])

    return Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
            "reference": reference_contexts,
        }
    )


def run_ragas_evaluation(
    settings: AppSettings,
    benchmark_path: Path | None = None,
    *,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    benchmark_path = benchmark_path or settings.paths.benchmark
    rows = load_benchmark(benchmark_path)
    if not rows:
        raise ValueError(f"No benchmark rows in {benchmark_path}")

    dataset = benchmark_to_ragas_dataset(rows, settings)

    llm = LangchainLLMWrapper(get_rag_llm(settings))
    embeddings = LangchainEmbeddingsWrapper(get_embeddings(settings))

    metrics = [METRIC_MAP[m] for m in settings.evaluation.metrics if m in METRIC_MAP]
    if not metrics:
        raise ValueError("No valid RAGAS metrics configured.")

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )
    df = result.to_pandas()
    if output_csv:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
