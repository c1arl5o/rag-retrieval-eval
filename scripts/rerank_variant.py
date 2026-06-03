"""Re-rank the saved P2 candidates with a chosen cross-encoder. P3 variants.

run_retrieval.py already proved P3 == a reordering of P2's top candidate_k
(verified: identical candidate sets for every query). So re-ranking the saved
rankings_p2.json reproduces a P3 pipeline EXACTLY while skipping the index
rebuild and the P1/P2 passes — cheap enough to compare several rerankers.

Defaults to cfg.rerank['model'] -> outputs/rankings_p3.json (the primary P3).
Set RERANK_MODEL / RERANK_OUT to reproduce an ablation, e.g.:
    RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2" RERANK_OUT=p3_minilm \
        python -m scripts.rerank_variant

Writes (in outputs/): rankings_{out}.json, retrieval_metrics_{out}.json,
latency_rerank_{out}.json (the rerank-only per-query stage cost, for H3).
"""
from __future__ import annotations

import json
import os
from statistics import mean, median, quantiles
from time import perf_counter

from rag_eval.config import DATA_DIR, OUTPUTS_DIR, load_config
from rag_eval.data import build_gold, chunk_documents, load_raw
from rag_eval.index import CrossEncoderReranker
from rag_eval.metrics import aggregate

DEVICE = "mps"
WARMUP = 10


def main() -> None:
    cfg = load_config()
    model_name = os.environ.get("RERANK_MODEL", cfg.rerank["model"])
    out = os.environ.get("RERANK_OUT", "p3")
    ck = cfg.retrieval["candidate_k"]

    corpus, raw_queries = load_raw(
        str(DATA_DIR / cfg.data["corpus_file"]), str(DATA_DIR / cfg.data["queries_file"])
    )
    chunks = chunk_documents(corpus, cfg.chunking["size_words"], cfg.chunking["overlap_words"])
    queries, _ = build_gold(raw_queries, chunks)
    chunk_text = {c.chunk_id: c.text for c in chunks}
    by_id = {q.query_id: q for q in queries}

    p2 = json.loads((OUTPUTS_DIR / "rankings_p2.json").read_text())
    reranker = CrossEncoderReranker(model_name, cfg.rerank["batch_size"], device=DEVICE)
    print(f"reranking P2 candidates (top-{ck}) with {model_name} -> {out}")

    qids = list(p2.keys())
    for qid in qids[:WARMUP]:  # warm the model/MPS before timing
        reranker.rerank(by_id[qid].text, p2[qid][:ck], chunk_text)

    rankings, per_query, lat_ms = {}, [], []
    for qid in qids:
        q = by_id[qid]
        cands = p2[qid][:ck]
        t0 = perf_counter()
        ranked = reranker.rerank(q.text, cands, chunk_text)
        lat_ms.append((perf_counter() - t0) * 1000.0)
        rankings[qid] = ranked
        per_query.append({"retrieved": ranked, "relevant": q.gold_chunks, "qtype": q.qtype})

    (OUTPUTS_DIR / f"rankings_{out}.json").write_text(json.dumps(rankings))
    metrics = aggregate(per_query, cfg.retrieval["top_k"], by_type=True)
    (OUTPUTS_DIR / f"retrieval_metrics_{out}.json").write_text(json.dumps(metrics, indent=2))

    p90 = quantiles(lat_ms, n=10)[8] if len(lat_ms) >= 10 else max(lat_ms)
    rerank_lat = {
        "model": model_name, "device": DEVICE, "stage": "rerank_only",
        "median_ms": round(median(lat_ms), 2), "p90_ms": round(p90, 2),
        "mean_ms": round(mean(lat_ms), 2), "n": len(lat_ms),
    }
    (OUTPUTS_DIR / f"latency_rerank_{out}.json").write_text(json.dumps(rerank_lat, indent=2))
    print(f"{out} overall:", metrics["overall"])
    print(f"{out} rerank latency:", rerank_lat)


if __name__ == "__main__":
    main()
