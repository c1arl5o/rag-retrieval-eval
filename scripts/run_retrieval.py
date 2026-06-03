"""Run P1/P2/P3 over all queries and write retrieval metrics. PRIMARY result.

Produces (in outputs/):
  rankings_{p1,p2,p3}.json     -- query_id -> ranked chunk ids (for RAGAS reuse)
  retrieval_metrics_{p}.json   -- overall + per-question-type, all k (H1/H2/H4)
  gold_coverage.json           -- fact-match sanity check (data trustworthiness)
  latency.json                 -- per-pipeline wall-clock latency (RQ2/H3)

This is the spine of the thesis and needs NO Azure credit — fully local.

Latency (H3): each pipeline is timed per query on a single warm pass. Because
the pipelines are nested (P1 ⊂ P2 ⊂ P3 share the same corpus/model), the median
deltas decompose the per-stage cost: median(P2)-median(P1) ≈ BM25+fusion,
median(P3)-median(P2) ≈ cross-encoder rerank. Wall-clock, single process, warm
cache; the hardware/device is recorded in latency.json for the thesis methods.
"""
from __future__ import annotations

import json
import platform
from statistics import median, quantiles

from rag_eval.config import DATA_DIR, OUTPUTS_DIR, load_config
from rag_eval.data import build_gold, chunk_documents, load_raw
from rag_eval.index import Bm25Index, CrossEncoderReranker, DenseIndex
from rag_eval.metrics import aggregate
from rag_eval.pipelines import p1_dense, p2_hybrid, p3_rerank

DEVICE = "mps"
WARMUP_QUERIES = 10  # untimed passes to warm the model/MPS kernels before timing


def _latency_summary(ms: list[float]) -> dict:
    """Robust central tendency for a list of per-query latencies (milliseconds)."""
    p90 = quantiles(ms, n=10)[8] if len(ms) >= 10 else max(ms)
    return {
        "median_ms": round(median(ms), 2),
        "p90_ms": round(p90, 2),
        "mean_ms": round(sum(ms) / len(ms), 2),
        "n": len(ms),
    }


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
                       cfg.embedding["normalize"], device=DEVICE,
                       batch_size=cfg.embedding["batch_size"])
    dense.build(chunk_ids, chunk_texts)
    bm25 = Bm25Index(); bm25.build(chunk_ids, chunk_texts)
    reranker = CrossEncoderReranker(cfg.rerank["model"], cfg.rerank["batch_size"], device=DEVICE)

    ck, rrf = cfg.retrieval["candidate_k"], cfg.retrieval["rrf_k"]
    runners = {
        "p1": lambda q: p1_dense(q, dense, ck),
        "p2": lambda q: p2_hybrid(q, dense, bm25, ck, rrf),
        "p3": lambda q: p3_rerank(q, dense, bm25, reranker, chunk_text, ck, rrf),
    }

    # Warm the model + MPS kernels so the first timed query isn't an outlier.
    # p3 exercises every component (dense, bm25, rerank), so it warms all paths.
    for q in queries[:WARMUP_QUERIES]:
        runners["p3"](q.text)

    from time import perf_counter
    latencies: dict[str, list[float]] = {}
    for name, run in runners.items():
        per_query, rankings, lat_ms = [], {}, []
        for q in queries:
            t0 = perf_counter()
            ranked = run(q.text)
            lat_ms.append((perf_counter() - t0) * 1000.0)
            rankings[q.query_id] = ranked
            per_query.append({"retrieved": ranked, "relevant": q.gold_chunks, "qtype": q.qtype})
        latencies[name] = lat_ms
        (OUTPUTS_DIR / f"rankings_{name}.json").write_text(json.dumps(rankings))
        metrics = aggregate(per_query, cfg.retrieval["top_k"], by_type=True)
        (OUTPUTS_DIR / f"retrieval_metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
        print(name, metrics["overall"])

    # Per-pipeline latency + per-stage deltas from the medians (H3).
    per_pipeline = {name: _latency_summary(ms) for name, ms in latencies.items()}
    med = {name: per_pipeline[name]["median_ms"] for name in per_pipeline}
    latency_report = {
        "device": DEVICE,
        "platform": platform.platform(),
        "warmup_queries": WARMUP_QUERIES,
        "per_pipeline": per_pipeline,
        "stage_delta_ms": {
            "p1_dense": med["p1"],
            "p2_add_bm25_fusion": round(med["p2"] - med["p1"], 2),
            "p3_add_rerank": round(med["p3"] - med["p2"], 2),
        },
    }
    (OUTPUTS_DIR / "latency.json").write_text(json.dumps(latency_report, indent=2))
    print("latency (median ms):", med, "| stage deltas:", latency_report["stage_delta_ms"])


if __name__ == "__main__":
    main()
