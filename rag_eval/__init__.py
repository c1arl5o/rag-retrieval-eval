"""rag_eval — retrieval-strategy comparison for the bachelor thesis.

Pipelines: P1 dense · P2 hybrid (BM25+dense, RRF) · P3 hybrid + cross-encoder.
The generator and embedding model are held FIXED across all three so that any
metric difference is attributable to the retrieval stage alone.
"""

__version__ = "0.1.0"
