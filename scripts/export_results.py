"""Turn outputs/*.json|csv into thesis-ready figures (PDF) and tables (.tex).

Writes to outputs/figures/ and outputs/tables/. You then COPY the final files
into the thesis repo (../thesis-write/figures, ../thesis-write/tables) and
commit them THERE, citing this repo's commit hash for provenance. See README.

Artefacts (one bundle per thesis claim):
  * fig_recall_ndcg.pdf   Recall@k & nDCG@k per pipeline        (H1, H2)
  * fig_by_type.pdf       nDCG@10 per question type per pipeline (H4)
  * fig_latency_quality.pdf  median latency vs nDCG@10           (H3)
  * tab_overall.tex       overall retrieval metrics              (H1, H2)
  * tab_by_type.tex       per-question-type metrics              (H4)
  * tab_latency.tex       per-stage latency + deltas             (H3)
  * tab_ragas.tex         RAGAS means (only if ragas_*.csv exist)(H2)

Reads only the documented output contract; ragas tables are skipped gracefully
if scripts/run_ragas.py has not been run yet. Numbers are never invented.
"""
from __future__ import annotations

import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from rag_eval.config import OUTPUTS_DIR, load_config  # noqa: E402

PIPELINES = ["p1", "p2", "p3"]
LABELS = {"p1": "P1 Dense", "p2": "P2 Hybrid", "p3": "P3 +Rerank"}
# Okabe-Ito colour-blind-safe palette (+ grey for the ablation reranker).
COLORS = {"p1": "#0072B2", "p2": "#E69F00", "p3": "#009E73", "p3_minilm": "#999999"}
FIG_DIR = OUTPUTS_DIR / "figures"
TAB_DIR = OUTPUTS_DIR / "tables"


def _load_optional(path):
    return json.loads(path.read_text()) if path.exists() else None


def _load_metrics() -> dict:
    out = {}
    for p in PIPELINES:
        path = OUTPUTS_DIR / f"retrieval_metrics_{p}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run scripts/run_retrieval.py first.")
        out[p] = json.loads(path.read_text())
    return out


def _latex_table(df: pd.DataFrame, caption: str, label: str, float_fmt: str = "%.3f") -> str:
    """Minimal booktabs table (needs \\usepackage{booktabs}); no jinja2/Styler dep."""
    cols = list(df.columns)
    colspec = "l" + "r" * (len(cols) - 1)
    lines = [
        r"\begin{table}[t]", r"\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}", r"\toprule",
        " & ".join(str(c) for c in cols) + r" \\", r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = [str(row[cols[0]])]
        for c in cols[1:]:
            v = row[c]
            cells.append(float_fmt % v if isinstance(v, (int, float)) else str(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _k_values(metrics: dict) -> list[int]:
    keys = metrics["p1"]["overall"].keys()
    return sorted(int(k.split("@")[1]) for k in keys if k.startswith("recall@"))


def fig_recall_ndcg(metrics: dict, ks: list[int]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    import numpy as np
    x = np.arange(len(ks))
    width = 0.26
    for metric, ax in zip(["recall", "ndcg"], axes):
        for i, p in enumerate(PIPELINES):
            vals = [metrics[p]["overall"][f"{metric}@{k}"] for k in ks]
            ax.bar(x + (i - 1) * width, vals, width, label=LABELS[p], color=COLORS[p])
        ax.set_xticks(x); ax.set_xticklabels([f"@{k}" for k in ks])
        ax.set_title(f"{'Recall' if metric == 'recall' else 'nDCG'}@k")
        ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("score")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_recall_ndcg.pdf"); plt.close(fig)


def fig_by_type(metrics: dict, k: int) -> None:
    import numpy as np
    types = sorted(metrics["p1"]["by_type"].keys())
    x = np.arange(len(types)); width = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, p in enumerate(PIPELINES):
        vals = [metrics[p]["by_type"][t][f"ndcg@{k}"] for t in types]
        ax.bar(x + (i - 1) * width, vals, width, label=LABELS[p], color=COLORS[p])
    ax.set_xticks(x); ax.set_xticklabels([t.replace("_query", "") for t in types])
    ax.set_ylabel(f"nDCG@{k}"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"Retrieval quality by question type (nDCG@{k})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_by_type.pdf"); plt.close(fig)


def fig_latency_quality(metrics: dict, latency: dict, k: int,
                        bge_rerank: dict | None, minilm_metrics: dict | None) -> None:
    """Quality (nDCG@k) vs median per-query latency. P3 latency = P2 + rerank cost.

    The bge rerank cost is measured rerank-only (rerank_variant), so P3(bge)
    latency is reconstructed as P2 median + bge rerank median; P3(MiniLM) uses
    its directly-measured full-pipeline median from the original run.
    """
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    p2_lat = latency["per_pipeline"]["p2"]["median_ms"]
    pts = [
        ("P1 Dense", latency["per_pipeline"]["p1"]["median_ms"],
         metrics["p1"]["overall"][f"ndcg@{k}"], COLORS["p1"]),
        ("P2 Hybrid", p2_lat, metrics["p2"]["overall"][f"ndcg@{k}"], COLORS["p2"]),
    ]
    if bge_rerank is not None:
        pts.append(("P3 +Rerank (bge)", p2_lat + bge_rerank["median_ms"],
                    metrics["p3"]["overall"][f"ndcg@{k}"], COLORS["p3"]))
    else:
        pts.append(("P3 +Rerank", latency["per_pipeline"]["p3"]["median_ms"],
                    metrics["p3"]["overall"][f"ndcg@{k}"], COLORS["p3"]))
    if minilm_metrics is not None:
        pts.append(("P3 +Rerank (MiniLM, abl.)", latency["per_pipeline"]["p3"]["median_ms"],
                    minilm_metrics["overall"][f"ndcg@{k}"], COLORS["p3_minilm"]))
    for label, lat, q, c in pts:
        ax.scatter(lat, q, color=c, s=80, zorder=3)
        ax.annotate(label, (lat, q), textcoords="offset points", xytext=(6, 4), fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("median latency per query (ms, log scale)")
    ax.set_ylabel(f"nDCG@{k}"); ax.grid(alpha=0.3, zorder=0)
    ax.set_title("Quality vs. latency per pipeline")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_latency_quality.pdf"); plt.close(fig)


def tab_overall(metrics: dict, ks: list[int]) -> None:
    rows = []
    for p in PIPELINES:
        o = metrics[p]["overall"]
        row = {"Pipeline": LABELS[p]}
        for k in ks:
            row[f"R@{k}"] = o[f"recall@{k}"]
            row[f"nDCG@{k}"] = o[f"ndcg@{k}"]
        row["MRR"] = o["mrr"]
        rows.append(row)
    df = pd.DataFrame(rows)
    (TAB_DIR / "tab_overall.tex").write_text(_latex_table(
        df, "Overall retrieval performance on MultiHop-RAG (null queries excluded).",
        "tab:overall"))


def tab_by_type(metrics: dict, k: int) -> None:
    types = sorted(metrics["p1"]["by_type"].keys())
    rows = []
    for t in types:
        row = {"Question type": t.replace("_query", "")}
        for p in PIPELINES:
            row[f"{LABELS[p]} R@{k}"] = metrics[p]["by_type"][t][f"recall@{k}"]
            row[f"{LABELS[p]} nDCG@{k}"] = metrics[p]["by_type"][t][f"ndcg@{k}"]
        rows.append(row)
    df = pd.DataFrame(rows)
    (TAB_DIR / "tab_by_type.tex").write_text(_latex_table(
        df, f"Retrieval performance by question type (Recall@{k}, nDCG@{k}).",
        "tab:bytype"))


def tab_latency(latency: dict, bge_rerank: dict | None) -> None:
    """Per-stage latency (H3): each stage's added median cost + cumulative total."""
    d = latency["stage_delta_ms"]
    dense, bm25, minilm = d["p1_dense"], d["p2_add_bm25_fusion"], d["p3_add_rerank"]
    rows = [
        {"Stage (cumulative pipeline)": "Dense retrieval (P1)",
         "added (ms)": dense, "total (ms)": dense},
        {"Stage (cumulative pipeline)": "+ BM25 + RRF fusion (P2)",
         "added (ms)": bm25, "total (ms)": dense + bm25},
    ]
    if bge_rerank is not None:
        bge = bge_rerank["median_ms"]
        rows.append({"Stage (cumulative pipeline)": "+ cross-encoder rerank, bge-reranker-base (P3)",
                     "added (ms)": bge, "total (ms)": dense + bm25 + bge})
    rows.append({"Stage (cumulative pipeline)": "+ cross-encoder rerank, MiniLM-L-6 (ablation)",
                 "added (ms)": minilm, "total (ms)": dense + bm25 + minilm})
    df = pd.DataFrame(rows)
    caption = (f"Per-query latency by stage (median ms, {latency.get('device','?')}). "
               "Each retrieval stage adds cost; cross-encoder reranking dominates "
               "and its cost scales with reranker size.")
    (TAB_DIR / "tab_latency.tex").write_text(_latex_table(df, caption, "tab:latency", "%.1f"))


def tab_rerank_ablation(metrics: dict, minilm_metrics: dict | None, ks: list[int]) -> bool:
    """Reranker-choice sensitivity: P2 vs P3(bge) vs P3(MiniLM) on key metrics (H2)."""
    if minilm_metrics is None:
        return False
    variants = [("P2 Hybrid (no rerank)", metrics["p2"]),
                ("P3 +Rerank: bge-reranker-base", metrics["p3"]),
                ("P3 +Rerank: MiniLM-L-6 (single-hop)", minilm_metrics)]
    rows = []
    for name, m in variants:
        o = m["overall"]
        row = {"Configuration": name}
        for k in ks:
            row[f"R@{k}"] = o[f"recall@{k}"]
            row[f"nDCG@{k}"] = o[f"ndcg@{k}"]
        row["MRR"] = o["mrr"]
        rows.append(row)
    df = pd.DataFrame(rows)
    (TAB_DIR / "tab_rerank_ablation.tex").write_text(_latex_table(
        df, "Reranker choice is decisive: a strong cross-encoder vs. a lighter "
            "single-hop one, both re-ranking the same P2 candidates.", "tab:rerank"))
    return True


def tab_ragas(cfg) -> bool:
    csvs = {p: OUTPUTS_DIR / f"ragas_{p}.csv" for p in PIPELINES}
    if not all(c.exists() for c in csvs.values()):
        return False
    metric_cols = cfg.ragas["metrics"]
    rows = []
    for p in PIPELINES:
        df = pd.read_csv(csvs[p])
        row = {"Pipeline": LABELS[p]}
        for m in metric_cols:
            row[m.replace("_", " ")] = df[m].mean(skipna=True) if m in df.columns else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    (TAB_DIR / "tab_ragas.tex").write_text(_latex_table(
        out, "RAGAS metrics (means over the stratified sample).", "tab:ragas"))
    return True


def main() -> None:
    cfg = load_config()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    metrics = _load_metrics()
    ks = _k_values(metrics)
    kmax = max(ks)

    # Optional ablation + bge rerank-cost inputs (present once the variant runs).
    minilm_metrics = _load_optional(OUTPUTS_DIR / "retrieval_metrics_p3_minilm.json")
    bge_rerank = _load_optional(OUTPUTS_DIR / "latency_rerank_p3.json")

    fig_recall_ndcg(metrics, ks)
    fig_by_type(metrics, kmax)
    tab_overall(metrics, ks)
    tab_by_type(metrics, kmax)

    if tab_rerank_ablation(metrics, minilm_metrics, ks):
        print("wrote reranker ablation table")
    else:
        print("retrieval_metrics_p3_minilm.json not found — skipping reranker ablation")

    latency = _load_optional(OUTPUTS_DIR / "latency.json")
    if latency is not None:
        fig_latency_quality(metrics, latency, kmax, bge_rerank, minilm_metrics)
        tab_latency(latency, bge_rerank)
        print("wrote latency figure + table")
    else:
        print("latency.json not found — skipping H3 latency artefacts")

    if tab_ragas(cfg):
        print("wrote RAGAS table")
    else:
        print("ragas_*.csv not found — skipping RAGAS table (run scripts/run_ragas.py)")

    print(f"figures -> {FIG_DIR}")
    print(f"tables  -> {TAB_DIR}")


if __name__ == "__main__":
    main()
