# CLAUDE.md — how to work in this repo

Instructions for any AI agent (and humans) contributing here. The goal of this
code is narrow and the bar is specific: **produce clean, defensible, reproducible
numbers that answer the thesis's three research questions.** Not state-of-the-art
results — *trustworthy* ones. When a choice trades cleverness for defensibility,
choose defensibility.

## 1. What this code is for

It is the experiment behind the thesis *"A Comparative Evaluation of Retrieval
Strategies in RAG."* It compares three retrieval pipelines on **MultiHop-RAG**:

- **P1** dense baseline · **P2** hybrid (BM25 + dense, RRF) · **P3** hybrid + cross-encoder rerank.

Every output here exists to support a hypothesis in the thesis:

| RQ | Hypothesis | What proves/refutes it | Produced by |
|----|-----------|------------------------|-------------|
| RQ1 | **H1** P2 > P1 on Recall@k / nDCG@k (largest gap on rare-term/exact-match) | retrieval metrics, overall + per-type | `run_retrieval.py` |
| RQ1 | **H2** P3 > P2 on context precision (top-k quality) | nDCG@k, RAGAS context precision | `run_retrieval.py` + `run_ragas.py` |
| RQ2 | **H3** each stage adds latency; quality-per-ms diminishes | per-stage latency + metric deltas | `run_retrieval.py` (timing) |
| RQ3 | **H4** ranking of strategies varies by question type; rerank helps most on multi-hop/comparison | per-question-type breakdown | `run_retrieval.py` (`by_type`) |

If a change doesn't help produce or sharpen one of these, it's out of scope.

## 2. Non-negotiables (these protect scientific validity)

1. **Only retrieval changes between P1/P2/P3.** Same corpus, same chunking, same
   query set, same embedding model, same generator, same prompt. If you touch one
   of those, you've broken the comparison. The embedding model and generator are
   *controlled variables* — pin them in `config.yaml` and never branch on pipeline.
2. **The gold set is sacred.** `data.build_gold()` decides relevance. It must stay
   deterministic and must report fact→chunk match coverage. Never silently drop
   unmatched facts; surface the number. Target >95% coverage — investigate lower.
3. **`null`-type queries have no gold passage.** Exclude them from all retrieval
   metrics (the code returns `None` and `aggregate()` drops them). They are only
   for the generator's refusal behaviour. Do not let them dilute Recall/nDCG/MRR.
4. **Retrieval embeddings are local and pinned.** Azure is for the generator and
   the RAGAS judge *only*. A hosted embedding endpoint can change under you; a
   pinned local model cannot. Reproducibility > marginal quality.
5. **Reproducibility is a result, not a nicety.** One seed (`config.seed`), set
   for every stochastic step. All parameters in `config.yaml`, never inline.
   Commit the lockfile. Anyone should reproduce the tables from a clean clone.
6. **Never invent numbers.** No placeholder/illustrative results in anything that
   feeds the thesis. If a run didn't happen, the table doesn't exist yet. Report
   failures, low coverage, and dropped queries honestly — that's threats-to-validity
   material, not something to hide.

## 3. Architecture (where things live)

```
config.py     loads config/config.yaml (the only place parameters live)
data.py       load MultiHop-RAG · chunk · build_gold  <- LINCHPIN, verify fields
index.py      DenseIndex (faiss) · Bm25Index · CrossEncoderReranker
pipelines.py  p1_dense · p2_hybrid (rrf_fuse) · p3_rerank  <- only composition differs
metrics.py    recall@k · ndcg@k · mrr · aggregate(by_type)  <- fully implemented + tested
azure_llm.py  generation + RAGAS judge clients (paid; .env creds)
ragas_eval.py stratified_sample · run_ragas  <- SPEC; wire to pinned ragas version
```

Data flow: `download` → `data` (chunks + gold) → `index` builds → `pipelines`
rank → `metrics` aggregate → `export_results` → figures/tables → thesis repo.

## 4. State of the scaffold

- **Done & trustworthy:** `metrics.py` (unit-tested), `pipelines.py` (RRF + composition),
  `config.py`, the index classes. Treat metrics math as correct — if you change it,
  update `tests/test_metrics.py` and justify it.
- **Implemented but VERIFY:** `data.py` field names (`url`, `body`, `question_type`,
  `evidence_list`, `fact`) — print one real record and reconcile before trusting.
  Same for `download_data.py` source identifiers.
- **Deliberate stubs (raise `NotImplementedError`):** `ragas_eval.run_ragas`,
  `scripts/run_ragas.py`, `scripts/export_results.py`. RAGAS's API churns across
  versions — implement against the **pinned** version's docs, not from memory or
  an old snippet. Confirm metric import paths, `evaluate()` signature, and dataset
  column names first.

## 5. Build order (do the cheap, high-value spine first)

1. `download_data.py` → verify schema → fix `data.py` field names.
2. Run `run_retrieval.py`, check `gold_coverage.json`. **This alone answers RQ1 and
   RQ3** (H1/H2-partial/H4) for free, locally. Get it solid before anything else.
3. Add per-stage **latency** logging in `run_retrieval.py` (warm cache, repeat,
   report medians) → RQ2/H3.
4. Only then `run_ragas.py` on the stratified sample (spends Azure credit).
5. `export_results.py` → figures + tables → copy into thesis, commit there.
6. The optional 4th pre-retrieval pipeline (HyDE/multi-query) is **out of scope
   unless steps 1–5 are done with time to spare.** Do not start it early.

## 6. Output contract

`run_retrieval.py` writes to `outputs/`: `gold_coverage.json`,
`rankings_{p1,p2,p3}.json` (query_id → ranked chunk ids; reused by RAGAS),
`retrieval_metrics_{p1,p2,p3}.json` (overall + `by_type`, all k). `run_ragas.py`
writes `ragas_{p1,p2,p3}.csv`. Keep these schemas stable — `export_results.py`
reads them. Outputs are gitignored; they are rebuilt, never committed.

## 7. Conventions

- Python ≥3.11, ruff (line length 100), type hints on public functions.
- `device="mps"` on the Mac. Corpus is tiny — exact FAISS search, no quantisation.
- Keep dependencies minimal; every paid Azure call costs thesis budget — batch and
  sample, don't sweep.
- Run `pytest -q` after touching `metrics.py` or `pipelines.py`.
- Secrets only via `.env` (gitignored). Never print or commit keys.

## 8. Relationship to the thesis repo

The thesis lives in the sibling `../thesis-write` (LaTeX). This repo owns code,
data handling, and raw outputs; the thesis owns prose and the final rendered
figures/tables. The bridge is one-way: `export_results.py` → copy final
PDFs/`.tex` into the thesis → commit them there → cite this repo's commit hash.
Do not pull LaTeX into this repo or data into the thesis repo.
