"""Load MultiHop-RAG, chunk the corpus, and build per-query gold chunk sets.

THE LINCHPIN OF THE WHOLE STUDY is build_gold(): it decides which chunk(s)
count as relevant for each query. If this is wrong, every retrieval number is
wrong. It is therefore: deterministic, and it REPORTS its match coverage so we
can prove the gold set is sound (target >95%; investigate anything lower).

VERIFY before trusting:
  * field names below against the real JSON (print one record first);
  * that every evidence `fact` is locatable in its source document body.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass
class Query:
    query_id: str
    text: str
    answer: str
    qtype: str
    gold_chunks: set[str] = field(default_factory=set)
    facts: list[str] = field(default_factory=list)


def _norm(s: str) -> str:
    """Whitespace/case normalisation for robust substring matching."""
    return re.sub(r"\s+", " ", s).strip().lower()


def chunk_documents(corpus: list[dict], size_words: int, overlap_words: int) -> list[Chunk]:
    """Deterministic sliding word-window chunker. doc_id := source url (VERIFY)."""
    chunks: list[Chunk] = []
    step = size_words - overlap_words
    for doc in corpus:
        doc_id = doc["url"]                 # VERIFY field name
        words = doc["body"].split()         # VERIFY field name
        for start in range(0, max(len(words), 1), step):
            window = words[start : start + size_words]
            if not window:
                continue
            chunks.append(Chunk(f"{doc_id}::{start}", doc_id, " ".join(window)))
    return chunks


def build_gold(queries: list[dict], chunks: list[Chunk]) -> tuple[list[Query], dict]:
    """Map each evidence `fact` to the chunk(s) whose text contains it.

    Returns (queries, coverage_report). coverage_report drives a printed sanity
    check — record the matched-fact ratio in the thesis as evidence the gold
    set is trustworthy.
    """
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    norm_text = {c.chunk_id: _norm(c.text) for c in chunks}

    out: list[Query] = []
    matched_facts = total_facts = 0
    for i, q in enumerate(queries):
        qtype = q["question_type"]          # VERIFY field name
        facts = [e["fact"] for e in q.get("evidence_list", [])]  # VERIFY
        gold: set[str] = set()
        for ev in q.get("evidence_list", []):
            total_facts += 1
            nf = _norm(ev["fact"])
            # restrict to the evidence's own document when possible
            candidates = by_doc.get(ev.get("url", ""), chunks)
            hit = next((c.chunk_id for c in candidates if nf in norm_text[c.chunk_id]), None)
            if hit:
                gold.add(hit)
                matched_facts += 1
        out.append(Query(f"q{i}", q["query"], q.get("answer", ""), qtype, gold, facts))

    coverage = {
        "facts_total": total_facts,
        "facts_matched": matched_facts,
        "fact_match_ratio": (matched_facts / total_facts) if total_facts else 0.0,
        "queries_with_no_gold": sum(1 for q in out if not q.gold_chunks and "null" not in q.qtype),
    }
    return out, coverage


def load_raw(corpus_path: str, queries_path: str) -> tuple[list[dict], list[dict]]:
    with open(corpus_path, encoding="utf-8") as fh:
        corpus = json.load(fh)
    with open(queries_path, encoding="utf-8") as fh:
        queries = json.load(fh)
    return corpus, queries
