"""
Hybrid retrieval: score = alpha * dense + (1 - alpha) * BM25.

Dense (Milvus HNSW, cosine) and BM25 each return their top 50 chunks. Each
score list is min-max normalised over its own candidates; a chunk missing
from one list gets 0 for that component. alpha = 1 is dense only and
alpha = 0 is BM25 only.
"""
import os

import config
from retrieval import bm25_index
from retrieval.embeddings import embed_query
from utils.group_by_file_id import group_by_file_id
from utils.rerank_results_with_model import rerank_results_with_model_parallel
from vectorstore.milvus_client import MilvusClient

_milvus = None


def milvus() -> MilvusClient:
    global _milvus
    if _milvus is None:
        _milvus = MilvusClient()
    return _milvus


def _minmax(hits: list[dict]) -> dict[str, float]:
    if not hits:
        return {}
    scores = [h["score"] for h in hits]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return {h["chunk_id"]: 1.0 for h in hits}
    return {h["chunk_id"]: (h["score"] - lo) / (hi - lo) for h in hits}


def candidates(query: str) -> dict:
    """Raw dense and BM25 hits for a query. Computed once, fused for any alpha."""
    client = milvus()
    return {
        "dense": client.dense_search(embed_query(query)),
        "bm25": bm25_index.get_index(client).search(query),
    }


def fuse(cands: dict, alpha: float, top_k: int = config.FUSED_TOP_K) -> list[dict]:
    dense, sparse = _minmax(cands["dense"]), _minmax(cands["bm25"])
    chunks = bm25_index.get_index(milvus()).chunks
    fused = []
    for chunk_id in set(dense) | set(sparse):
        row = chunks.get(chunk_id)
        if row is None:  # inserted after the BM25 index was built
            continue
        d, s = dense.get(chunk_id, 0.0), sparse.get(chunk_id, 0.0)
        fused.append({
            "chunk_id": chunk_id,
            "file_id": row["file_id"],
            "file_name": row["file_name"],
            "lang": row["lang"],
            "chunk": row["chunk"],
            "dense_score": round(d, 4),
            "bm25_score": round(s, 4),
            "fused_score": alpha * d + (1 - alpha) * s,
        })
    fused.sort(key=lambda c: (c["fused_score"], c["chunk_id"]), reverse=True)
    return fused[:top_k]


def search(query: str, alpha: float = config.ALPHA, rerank: bool = True,
           cands: dict | None = None, top_files: int = config.TOP_FILES) -> dict:
    """Full pipeline. Returns ranked chunks and the top files."""
    cands = cands or candidates(query)
    ranked = fuse(cands, alpha)
    if rerank and ranked:
        ranked = rerank_results_with_model_parallel(query, ranked, os.getenv("GEMINI_API_KEY"))
    score_key = "rerank_score" if rerank else "fused_score"
    return {"chunks": ranked,
            "files": group_by_file_id(ranked, top_n=top_files, score_key=score_key)}
