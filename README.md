# rag-retrieval-eval

Experiment code for the bachelor thesis *"A Comparative Evaluation of Retrieval
Strategies in Retrieval-Augmented Generation."* Compares three retrieval
pipelines on the **MultiHop-RAG** benchmark (Tang & Yang, 2024), holding the
generator and embedding model fixed so that any difference is attributable to
the retrieval stage.

| Pipeline | Strategy |
|----------|----------|
| **P1** | Dense baseline — single-stage vector search |
| **P2** | Hybrid — BM25 + dense, fused with RRF |
| **P3** | Hybrid + cross-encoder re-ranking |

**Metrics:** primary = retrieval (Recall@k, nDCG@k, MRR) against passage-level
ground truth; secondary = RAGAS (context precision/recall, faithfulness, answer
relevancy) on a stratified sample; latency logged per stage.

> AI agents: read **[CLAUDE.md](./CLAUDE.md)** before changing anything.

## Setup

```bash
# uv (recommended)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
uv lock                       # commit uv.lock — that's the reproducibility record

# or plain pip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env          # fill in Azure OpenAI creds (generation + judge only)
```

Runs locally on a MacBook (Apple Silicon, `device="mps"`). No discrete GPU needed.

## Run

```bash
python scripts/download_data.py     # once — VERIFY dataset source first
python scripts/run_retrieval.py     # PRIMARY metrics, fully local, no Azure
python scripts/run_ragas.py         # SECONDARY metrics, uses Azure credit
python scripts/export_results.py    # -> figures (PDF) + tables (.tex)
pytest -q                           # metrics sanity checks
```

## Results → thesis

`export_results.py` writes to `outputs/figures/` and `outputs/tables/`
(gitignored). Copy the **final** ones into the thesis repo
(`../thesis-write/figures`, `../thesis-write/tables`), commit them *there*, and
cite this repo's commit hash for provenance. Raw data and code stay here; only
small rendered artefacts cross over.

## Layout

```
config/config.yaml   every tunable parameter (versioned; thesis appendix)
rag_eval/            data · index · pipelines · metrics · azure_llm · ragas_eval
scripts/             download · run_retrieval · run_ragas · export_results
tests/               metrics correctness
```
