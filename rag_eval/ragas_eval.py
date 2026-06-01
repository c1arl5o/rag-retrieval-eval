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


def run_ragas(samples: list[dict], metric_names: list[str]):
    """`samples` rows: {question, answer, contexts: list[str], ground_truth}.

    Returns a per-row DataFrame. Pseudocode against ragas 0.2.x — VERIFY:

        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (context_precision, context_recall,
                                    faithfulness, answer_relevancy)
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from rag_eval.azure_llm import ragas_llm_and_embeddings

        llm, emb = ragas_llm_and_embeddings()
        ds = Dataset.from_list(samples)
        result = evaluate(ds, metrics=[...selected...],
                          llm=LangchainLLMWrapper(llm),
                          embeddings=LangchainEmbeddingsWrapper(emb))
        return result.to_pandas()
    """
    raise NotImplementedError("Wire to the pinned ragas version — see docstring.")
