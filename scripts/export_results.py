"""Turn outputs/*.json|csv into thesis-ready figures (PDF) and tables (.tex).

Writes to outputs/figures/ and outputs/tables/. You then COPY the final files
into the thesis repo (../thesis-write/figures, ../thesis-write/tables) and
commit them THERE, citing this repo's commit hash for provenance. See README.

Suggested artefacts (one per thesis claim):
  * bar chart: Recall@k & nDCG@k per pipeline (H1, H2)
  * grouped bars: metric per question type, per pipeline (H4)
  * latency-vs-quality scatter / table (H3)
  * booktabs .tex tables via pandas DataFrame.to_latex()
"""
from __future__ import annotations


def main() -> None:
    raise NotImplementedError(
        "Read outputs/retrieval_metrics_*.json (+ ragas/latency), render with "
        "matplotlib to outputs/figures/*.pdf and pandas .to_latex() to "
        "outputs/tables/*.tex. Keep styling minimal and colour-blind safe."
    )


if __name__ == "__main__":
    main()
