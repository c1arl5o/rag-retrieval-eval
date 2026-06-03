"""Download MultiHop-RAG into data/. Run once.

Source (verified live): the Hugging Face Hub dataset `yixuantt/MultiHopRAG`,
which ships two JSON files at the repo root:
  * corpus.json     -> list[dict] with fields incl. `url`, `body`   (609 docs)
  * MultiHopRAG.json-> list[dict] with `query`, `answer`,
                       `question_type`, `evidence_list[*].fact|url` (2556 queries)

Field names were reconciled against rag_eval/data.py: all the "VERIFY" markers
there (url, body, question_type, evidence_list, fact) match this source exactly.
Re-running is idempotent (files are overwritten from the HF cache).
"""
from __future__ import annotations

import json
import shutil
from collections import Counter

from huggingface_hub import hf_hub_download

from rag_eval.config import DATA_DIR, load_config


def main() -> None:
    cfg = load_config()
    DATA_DIR.mkdir(exist_ok=True)
    repo = cfg.data["hf_repo"]
    files = [cfg.data["corpus_file"], cfg.data["queries_file"]]

    print(f"Fetching {repo} -> {DATA_DIR}")
    for fname in files:
        cached = hf_hub_download(repo, fname, repo_type="dataset")
        dest = DATA_DIR / fname
        shutil.copyfile(cached, dest)
        print(f"  {fname:<18} {dest.stat().st_size / 1e6:5.1f} MB")

    # Sanity check: report record counts and type distribution so a bad/partial
    # download is caught immediately rather than at retrieval time.
    corpus = json.load(open(DATA_DIR / cfg.data["corpus_file"], encoding="utf-8"))
    queries = json.load(open(DATA_DIR / cfg.data["queries_file"], encoding="utf-8"))
    print(f"\ncorpus docs : {len(corpus)}")
    print(f"queries     : {len(queries)}")
    print("by type     :", dict(Counter(q["question_type"] for q in queries).most_common()))


if __name__ == "__main__":
    main()
