"""Dense (FAISS) + sparse (BM25) indexes and the cross-encoder re-ranker.

The corpus is small (~few thousand chunks) so we use exact search throughout
(FAISS IndexFlatIP). The embedding model is loaded once and held FIXED across
all pipelines. On the M3, set device="mps".

NOTE: library call signatures (sentence-transformers / faiss) are stable but
should still be sanity-checked against the PINNED versions on first run.
"""
from __future__ import annotations

import re

import numpy as np


class DenseIndex:
    def __init__(self, model_name: str, query_instruction: str = "",
                 normalize: bool = True, device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.query_instruction = query_instruction
        self.normalize = normalize
        self.batch_size = batch_size
        self._index = None
        self._ids: list[str] = []

    def build(self, chunk_ids: list[str], chunk_texts: list[str]) -> None:
        import faiss
        emb = self.model.encode(
            chunk_texts, batch_size=self.batch_size,
            normalize_embeddings=self.normalize, show_progress_bar=True,
        ).astype("float32")
        self._index = faiss.IndexFlatIP(emb.shape[1])
        self._index.add(emb)
        self._ids = list(chunk_ids)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = self.model.encode(
            [self.query_instruction + query], normalize_embeddings=self.normalize
        ).astype("float32")
        scores, idx = self._index.search(q, min(k, len(self._ids)))
        return [(self._ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i != -1]


class Bm25Index:
    _token = re.compile(r"\w+")

    def __init__(self):
        self._bm25 = None
        self._ids: list[str] = []

    @classmethod
    def _tok(cls, text: str) -> list[str]:
        return cls._token.findall(text.lower())

    def build(self, chunk_ids: list[str], chunk_texts: list[str]) -> None:
        from rank_bm25 import BM25Okapi
        self._bm25 = BM25Okapi([self._tok(t) for t in chunk_texts])
        self._ids = list(chunk_ids)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(self._tok(query))
        top = np.argsort(scores)[::-1][:k]
        return [(self._ids[i], float(scores[i])) for i in top]


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size

    def rerank(self, query: str, candidate_ids: list[str], chunk_text: dict[str, str]) -> list[str]:
        pairs = [(query, chunk_text[cid]) for cid in candidate_ids]
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        order = np.argsort(scores)[::-1]
        return [candidate_ids[i] for i in order]
