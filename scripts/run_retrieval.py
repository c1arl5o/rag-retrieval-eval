"""Run P1/P2/P3 over all queries and write retrieval metrics. PRIMARY result.

Produces (in outputs/):
  rankings_{p1,p2,p3}.json   -- query_id -> ranked chunk ids (for RAGAS reuse)
  retrieval_metrics.json     -- overall + per-question-type, all k (H1/H2/H4)
  gold_coverage.json         -- fact-match sanity check (data trustworthiness)

This is the spine of the thesis and needs NO Azure credit — fully local.
"""
from __future__ import annotations

import json

from rag_eval.config import DATA_DIR, OUTPUTS_DIR, load_config
from rag_eval.data import build_gold, chunk_documents, load_raw
from rag_eval.index import Bm25Index, CrossEncoderReranker, DenseIndex
from rag_eval.metrics import aggregate
from rag_eval.pipelines import p1_dense, p2_hybrid, p3_rerank


def main() -> None:
    cfg = load_config()
    OUTPUTS_DIR.mkdir(exist_ok=True)

    corpus, raw_queries = load_raw(
        str(DATA_DIR / cfg.data["corpus_file"]), str(DATA_DIR / cfg.data["queries_file"])
    )
    chunks = chunk_documents(corpus, cfg.chunking["size_words"], cfg.chunking["overlap_words"])
    queries, coverage = build_gold(raw_queries, chunks)
    (OUTPUTS_DIR / "gold_coverage.json").write_text(json.dumps(coverage, indent=2))
    print("gold coverage:", coverage)

    chunk_ids = [c.chunk_id for c in chunks]
    chunk_texts = [c.text for c in chunks]
    chunk_text = dict(zip(chunk_ids, chunk_texts))

    dense = DenseIndex(cfg.embedding["model"], cfg.embedding["query_instruction"],
                       cfg.embedding["normalize"], device="mps",
                       batch_size=cfg.embedding["batch_size"])
    dense.build(chunk_ids, chunk_texts)
    bm25 = Bm25Index(); bm25.build(chunk_ids, chunk_texts)
    reranker = CrossEncoderReranker(cfg.rerank["model"], cfg.rerank["batch_size"], device="mps")

    ck, rrf = cfg.retrieval["candidate_k"], cfg.retrieval["rrf_k"]
    runners = {
        "p1": lambda q: p1_dense(q, dense, ck),
        "p2": lambda q: p2_hybrid(q, dense, bm25, ck, rrf),
        "p3": lambda q: p3_rerank(q, dense, bm25, reranker, chunk_text, ck, rrf),
    }

    for name, run in runners.items():
        per_query, rankings = [], {}
        for q in queries:
            ranked = run(q.text)
            rankings[q.query_id] = ranked
            per_query.append({"retrieved": ranked, "relevant": q.gold_chunks, "qtype": q.qtype})
        (OUTPUTS_DIR / f"rankings_{name}.json").write_text(json.dumps(rankings))
        metrics = aggregate(per_query, cfg.retrieval["top_k"], by_type=True)
        (OUTPUTS_DIR / f"retrieval_metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
        print(name, metrics["overall"])


if __name__ == "__main__":
    main()
