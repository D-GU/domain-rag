__all__ = ["run_ragas_evaluation"]


def __getattr__(name: str):
    if name == "run_ragas_evaluation":
        from domain_rag.evaluation.ragas_eval import run_ragas_evaluation

        return run_ragas_evaluation
    raise AttributeError(name)
