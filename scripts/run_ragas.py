"""Generate answers for a stratified sample and score them with RAGAS.

SECONDARY result. Reuses rankings_{p1,p2,p3}.json from run_retrieval.py so the
contexts fed to the generator are exactly the retrieved top-k. Uses Azure.
Writes outputs/ragas_{p1,p2,p3}.csv.
"""
from __future__ import annotations

# import json
# from rag_eval.config import ...
# from rag_eval.azure_llm import generate_answer
# from rag_eval.ragas_eval import stratified_sample, run_ragas


def main() -> None:
    raise NotImplementedError(
        "1. load queries + rankings_{p}.json\n"
        "2. sample = stratified_sample(...)\n"
        "3. for each sampled query: contexts = top-k chunk texts from the ranking;\n"
        "   answer = generate_answer(query, contexts)\n"
        "4. run_ragas(rows, cfg.ragas['metrics']).to_csv(...)\n"
        "Wire run_ragas to the pinned ragas version first (see ragas_eval.py)."
    )


if __name__ == "__main__":
    main()
