"""
In-memory BM25 (Okapi, k1=1.5, b=0.75) over every chunk in Milvus.

Terms come from preprocess.analyzer.analyze() at ingestion time and are
stored in Milvus, so the index is rebuilt from Milvus without re-analysing.
The index also caches chunk text and metadata for the hybrid stage.
"""
import threading

import numpy as np
from rank_bm25 import BM25Okapi

import config
from preprocess.analyzer import analyze


class BM25Index:
    def __init__(self, milvus):
        self.chunks: dict[str, dict] = {}
        self.ids: list[str] = []
        corpus = []
        for row in milvus.iter_all():
            self.chunks[row["chunk_id"]] = row
            self.ids.append(row["chunk_id"])
            corpus.append(row["bm25_terms"].split())
        self.bm25 = BM25Okapi(corpus, k1=config.BM25_K1, b=config.BM25_B) if corpus else None

    def search(self, query: str, top_k: int = config.BM25_TOP_K) -> list[dict]:
        terms = analyze(query)
        if not terms or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(terms)
        top = np.argsort(scores)[::-1][:top_k]
        return [{"chunk_id": self.ids[i], "score": float(scores[i])} for i in top if scores[i] > 0]


_index = None
_lock = threading.Lock()


def get_index(milvus) -> BM25Index:
    global _index
    with _lock:
        if _index is None:
            _index = BM25Index(milvus)
        return _index


def invalidate():
    """Call after ingestion so the next search rebuilds the index."""
    global _index
    with _lock:
        _index = None
