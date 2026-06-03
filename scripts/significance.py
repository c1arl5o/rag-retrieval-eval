"""Significance of the pipeline differences. Turns "P3 > P2" into a tested claim.

Two paired families (same queries through every pipeline, so differences are paired):
  * RETRIEVAL — per-query Recall@k / nDCG@k / MRR over the 2255 non-null queries
    (recomputed from rankings_{p}.json + the gold set).
  * RAGAS — the per-row metric values from ragas_{p}.csv (the 159-query sample),
    with pairwise NaN deletion (the few refusal-driven NaNs; see thesis notes).

For each (metric, comparison) we report: mean paired difference, a 95% percentile
bootstrap CI on that mean (paired resampling, seeded), and a two-sided Wilcoxon
signed-rank p-value. p-values are Holm-corrected WITHIN each family. Writes
outputs/significance.json and outputs/tables/tab_significance.tex.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from rag_eval.config import DATA_DIR, OUTPUTS_DIR, load_config
from rag_eval.data import build_gold, chunk_documents, load_raw
from rag_eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

N_BOOT = 10000
COMPARISONS = [("p2", "p1"), ("p3", "p2"), ("p3", "p1")]  # (better, baseline) = b - a


def _bootstrap_ci(diffs: np.ndarray, seed: int, alpha: float = 0.05) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(N_BOOT, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 4), round(float(hi), 4)]


def _paired(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    """b - a, with pairwise NaN deletion. Returns mean diff, 95% CI, Wilcoxon p."""
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    d = b - a
    if np.allclose(d, 0):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(b, a, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p = float("nan")
    return {"n": int(mask.sum()), "mean_diff": round(float(d.mean()), 4),
            "ci95": _bootstrap_ci(d, seed), "p_raw": p}


def _holm(results: dict) -> None:
    """Holm-Bonferroni adjust p_raw across a family of tests; writes p_holm in place."""
    items = [(key, r["p_raw"]) for key, r in results.items() if not np.isnan(r["p_raw"])]
    m = len(items)
    for rank, (key, p) in enumerate(sorted(items, key=lambda kv: kv[1])):
        results[key]["p_holm"] = round(min(1.0, (m - rank) * p), 6)


def _per_query_retrieval(cfg) -> dict[str, dict[str, np.ndarray]]:
    """metric -> {pipeline -> aligned array of per-query values} over non-null queries."""
    corpus, raw_q = load_raw(str(DATA_DIR / cfg.data["corpus_file"]),
                             str(DATA_DIR / cfg.data["queries_file"]))
    chunks = chunk_documents(corpus, cfg.chunking["size_words"], cfg.chunking["overlap_words"])
    queries, _ = build_gold(raw_q, chunks)
    gold = {q.query_id: q.gold_chunks for q in queries if q.gold_chunks}
    order = list(gold)  # fixed query order shared by every pipeline

    rankings = {p: json.loads((OUTPUTS_DIR / f"rankings_{p}.json").read_text())
                for p in ("p1", "p2", "p3")}
    ks = cfg.retrieval["top_k"]
    metric_fns = {f"recall@{k}": (recall_at_k, k) for k in ks}
    metric_fns.update({f"ndcg@{k}": (ndcg_at_k, k) for k in ks})

    out: dict[str, dict[str, np.ndarray]] = {}
    for name, (fn, k) in metric_fns.items():
        out[name] = {p: np.array([fn(rankings[p][qid], gold[qid], k) for qid in order])
                     for p in ("p1", "p2", "p3")}
    out["mrr"] = {p: np.array([reciprocal_rank(rankings[p][qid], gold[qid]) for qid in order])
                  for p in ("p1", "p2", "p3")}
    return out


def _ragas_arrays(cfg) -> dict[str, dict[str, np.ndarray]]:
    dfs = {p: pd.read_csv(OUTPUTS_DIR / f"ragas_{p}.csv") for p in ("p1", "p2", "p3")}
    return {m: {p: dfs[p][m].to_numpy(dtype=float) for p in ("p1", "p2", "p3")}
            for m in cfg.ragas["metrics"]}


def _run_family(arrays: dict, seed: int) -> dict:
    results = {}
    for metric, by_pipe in arrays.items():
        for b, a in COMPARISONS:
            results[f"{metric}|{b}-{a}"] = _paired(by_pipe[a], by_pipe[b], seed)
    _holm(results)
    return results


def _tex(retr: dict, rag: dict) -> str:
    def star(r):
        p = r.get("p_holm", r["p_raw"])
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    rows = []
    for fam, metrics in [(retr, ["ndcg@10", "recall@10", "mrr"]),
                         (rag, ["context_precision", "answer_relevancy"])]:
        for m in metrics:
            for b, a in [("p2", "p1"), ("p3", "p2")]:
                r = fam[f"{m}|{b}-{a}"]
                rows.append((f"{m.replace('_',' ')} ({b.upper()}$-${a.upper()})",
                             r["mean_diff"], f"[{r['ci95'][0]}, {r['ci95'][1]}]", star(r)))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Paired significance of pipeline differences: mean difference, "
             r"95\% bootstrap CI, and Holm-corrected Wilcoxon significance "
             r"(***\,$p<0.001$, **\,$p<0.01$, *\,$p<0.05$, n.s.\ otherwise).}",
             r"\label{tab:significance}", r"\begin{tabular}{lrrl}", r"\toprule",
             r"Metric (comparison) & $\Delta$ & 95\% CI & sig. \\", r"\midrule"]
    for name, d, ci, s in rows:
        lines.append(f"{name} & {d:+.4f} & {ci} & {s} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    seed = cfg.seed
    retr = _run_family(_per_query_retrieval(cfg), seed)
    rag = _run_family(_ragas_arrays(cfg), seed)

    (OUTPUTS_DIR / "significance.json").write_text(
        json.dumps({"retrieval": retr, "ragas": rag, "n_boot": N_BOOT, "seed": seed}, indent=2))
    (OUTPUTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "tables" / "tab_significance.tex").write_text(_tex(retr, rag))

    print("Key results (mean diff, 95% CI, Holm-corrected Wilcoxon p):")
    for fam_name, fam in [("RETRIEVAL", retr), ("RAGAS", rag)]:
        print(f"\n{fam_name}:")
        keys = ([f"ndcg@10|{b}-{a}" for b, a in [("p2", "p1"), ("p3", "p2")]]
                + [f"recall@10|{b}-{a}" for b, a in [("p2", "p1"), ("p3", "p2")]]) \
            if fam_name == "RETRIEVAL" else \
            [f"context_precision|{b}-{a}" for b, a in [("p2", "p1"), ("p3", "p2")]]
        for key in keys:
            r = fam[key]
            print(f"  {key:24} Δ={r['mean_diff']:+.4f}  CI={r['ci95']}  "
                  f"p_holm={r.get('p_holm', float('nan')):.2e}  (n={r['n']})")


if __name__ == "__main__":
    main()
