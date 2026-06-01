"""Download MultiHop-RAG into data/. Run once.

VERIFY the source identifiers — these are best-effort and must be confirmed:
  * HF dataset hub: `yixuantt/MultiHopRAG`
  * GitHub mirror:  github.com/yixuantt/MultiHop-RAG  (dataset/ folder)
Print one record of each file afterwards and reconcile the field names used in
rag_eval/data.py (marked "VERIFY") before running the pipelines.
"""
from __future__ import annotations

from rag_eval.config import DATA_DIR, load_config


def main() -> None:
    cfg = load_config()
    DATA_DIR.mkdir(exist_ok=True)
    repo = cfg.data["hf_repo"]
    print(f"Fetching {repo} -> {DATA_DIR}")
    print("TODO: use huggingface_hub.snapshot_download or `datasets.load_dataset`,\n"
          "      then materialise corpus.json + MultiHopRAG.json into data/.\n"
          "      Confirm the file layout of the chosen source first.")


if __name__ == "__main__":
    main()
