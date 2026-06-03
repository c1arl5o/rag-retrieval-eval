"""RAGAS secondary metrics on a stratified sample.

SECONDARY to the retrieval metrics. Runs on a balanced sample (config.ragas)
because a full sweep is slow and costs Azure credit for no scientific gain at
this scale. Document the sample size + seed in the thesis.

!! RAGAS HAS A VOLATILE API. This module is a SPEC, not a guarantee. Before
   running, open the docs for the EXACT ragas version in the lockfile and
   confirm: the metric import paths, the `evaluate()` signature, and how the
   dataset is passed (column names). Adjust here; do not fight an old example.
"""
from __future__ import annotations

import random


def stratified_sample(queries, sample_size: int, qtypes: list[str], seed: int):
    """Even split across non-null question types (null queries have no gold)."""
    rng = random.Random(seed)
    typed = [q for q in queries if "null" not in q.qtype and q.gold_chunks]
    per_type = max(1, sample_size // max(1, len({q.qtype for q in typed})))
    buckets: dict[str, list] = {}
    for q in typed:
        buckets.setdefault(q.qtype, []).append(q)
    chosen = []
    for items in buckets.values():
        rng.shuffle(items)
        chosen.extend(items[:per_type])
    return chosen


# Maps the metric names in config.ragas['metrics'] to the ragas 0.2.15 metric
# singletons. Verified against the pinned version's ragas.metrics exports.
def _metric_registry() -> dict:
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    return {
        "context_precision": context_precision,   # needs user_input, contexts, reference
        "context_recall": context_recall,         # needs user_input, contexts, reference
        "faithfulness": faithfulness,             # needs user_input, response, contexts
        "answer_relevancy": answer_relevancy,     # needs response, contexts + embeddings
    }


def run_ragas(samples: list[dict], metric_names: list[str]):
    """Score retrieved-context + generated-answer rows with RAGAS.

    `samples` rows: {question, answer, contexts: list[str], ground_truth}.
    Returns a per-row pandas DataFrame (one column per metric + the inputs).

    Wired to the PINNED ragas 0.2.15 API (verified imports/signature):
      * native EvaluationDataset/SingleTurnSample column names
        (user_input, retrieved_contexts, response, reference);
      * Azure judge + embeddings injected via the Langchain*Wrapper objects;
      * raise_exceptions=False so one bad row yields NaN rather than aborting
        the whole (paid) run — caller reports the NaN count as a validity note.
    """
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    from rag_eval.azure_llm import ragas_llm_and_embeddings

    registry = _metric_registry()
    unknown = [m for m in metric_names if m not in registry]
    if unknown:
        raise ValueError(f"Unknown ragas metric(s): {unknown}. Known: {list(registry)}")
    selected = [registry[m] for m in metric_names]

    dataset = EvaluationDataset(samples=[
        SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=list(r["contexts"]),
            response=r["answer"],
            reference=r["ground_truth"],
        )
        for r in samples
    ])

    llm, emb = ragas_llm_and_embeddings()
    result = evaluate(
        dataset=dataset,
        metrics=selected,
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(emb),
        # Modest concurrency keeps us under Azure rate limits on a small budget.
        run_config=RunConfig(max_workers=4, timeout=180),
        raise_exceptions=False,
        show_progress=True,
    )
    return result.to_pandas()
