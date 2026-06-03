"""Generate answers for a stratified sample and score them with RAGAS.

SECONDARY result. Reuses rankings_{p1,p2,p3}.json from run_retrieval.py so the
contexts scored are exactly the retrieved top-k. Uses Azure (the only paid step).
Writes outputs/ragas_{p1,p2,p3}.csv (one row per sampled query) and prints the
per-pipeline metric means.

The sample is drawn ONCE and reused across P1/P2/P3 so the comparison is paired:
same questions, only the retrieved contexts differ. null-type queries are
excluded (no gold passage — see CLAUDE.md).
"""
from __future__ import annotations

import json

from tqdm import tqdm

from rag_eval.azure_llm import generate_answer
from rag_eval.config import DATA_DIR, OUTPUTS_DIR, load_config
from rag_eval.data import build_gold, chunk_documents, load_raw
from rag_eval.ragas_eval import run_ragas, stratified_sample


def main() -> None:
    cfg = load_config()
    k = cfg.ragas["context_k"]

    # Rebuild chunks + gold deterministically (same params as run_retrieval) to
    # recover the query metadata and the chunk_id -> text map the rankings index.
    corpus, raw_queries = load_raw(
        str(DATA_DIR / cfg.data["corpus_file"]), str(DATA_DIR / cfg.data["queries_file"])
    )
    chunks = chunk_documents(corpus, cfg.chunking["size_words"], cfg.chunking["overlap_words"])
    queries, _ = build_gold(raw_queries, chunks)
    chunk_text = {c.chunk_id: c.text for c in chunks}
    by_id = {q.query_id: q for q in queries}

    sample = stratified_sample(
        queries, cfg.ragas["sample_size"], cfg.data["question_types"], cfg.seed
    )
    print(f"sampled {len(sample)} queries "
          f"({ {t: sum(1 for q in sample if q.qtype == t) for t in {q.qtype for q in sample}} })")

    for name in ("p1", "p2", "p3"):
        ranking_path = OUTPUTS_DIR / f"rankings_{name}.json"
        if not ranking_path.exists():
            raise FileNotFoundError(f"{ranking_path} missing — run scripts/run_retrieval.py first.")
        rankings = json.loads(ranking_path.read_text())

        rows, failures = [], 0
        for q in tqdm(sample, desc=f"generate {name}"):
            top_ids = rankings[q.query_id][:k]
            contexts = [chunk_text[cid] for cid in top_ids if cid in chunk_text]
            try:
                answer = generate_answer(q.text, contexts)
            except Exception as exc:  # protect the paid run; record and continue
                failures += 1
                answer = ""
                tqdm.write(f"  generation failed for {q.query_id}: {type(exc).__name__}: {exc}")
            rows.append({
                "query_id": q.query_id,
                "qtype": q.qtype,
                "question": q.text,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": by_id[q.query_id].answer,
            })
        if failures:
            print(f"  [{name}] {failures}/{len(sample)} generations failed (answer left empty).")

        df = run_ragas(rows, cfg.ragas["metrics"])
        df.insert(0, "qtype", [r["qtype"] for r in rows])
        df.insert(0, "query_id", [r["query_id"] for r in rows])
        out_path = OUTPUTS_DIR / f"ragas_{name}.csv"
        df.to_csv(out_path, index=False)

        means = {m: round(float(df[m].mean(skipna=True)), 4)
                 for m in cfg.ragas["metrics"] if m in df.columns}
        nan_counts = {m: int(df[m].isna().sum()) for m in cfg.ragas["metrics"] if m in df.columns}
        print(f"{name} -> {out_path.name}  means={means}  nan={nan_counts}")


if __name__ == "__main__":
    main()
