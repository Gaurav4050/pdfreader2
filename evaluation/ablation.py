"""
Extra candidate lists for the ablation table.

BM25 on raw text:      lower-cased whitespace tokens of the stored chunk; no
                       IndicNLP tokenizer, stop-word removal or stemming.
Dense on preprocessed: the analysed terms (stop words removed, stemmed) are
                       embedded instead of the chunk text, and searched by exact
                       cosine in memory. Vectors are cached in evaluation/cache.

"Raw" means without lexical preprocessing. Stored chunks are already NFC and
IndicNLP normalised at ingestion, so Unicode normalisation is not ablated.
The main system embeds the stored chunk, i.e. it is "dense, raw text".
"""
import hashlib
import os

import numpy as np
from rank_bm25 import BM25Okapi

import config
from preprocess.analyzer import analyze
from retrieval.embeddings import embed_documents, embed_query

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def _raw_tokens(text: str) -> list[str]:
    return text.lower().split()


class RawBM25:
    def __init__(self, chunks: dict[str, dict]):
        self.ids = sorted(chunks)
        corpus = [_raw_tokens(chunks[i]["chunk"]) for i in self.ids]
        self.bm25 = BM25Okapi(corpus, k1=config.BM25_K1, b=config.BM25_B) if corpus else None

    def search(self, query: str, top_k: int = config.BM25_TOP_K) -> list[dict]:
        terms = _raw_tokens(query)
        if not terms or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(terms)
        top = np.argsort(scores)[::-1][:top_k]
        return [{"chunk_id": self.ids[i], "score": float(scores[i])} for i in top if scores[i] > 0]


class PreprocessedDense:
    def __init__(self, chunks: dict[str, dict], cache_dir: str = CACHE_DIR):
        self.ids = sorted(i for i in chunks if chunks[i]["bm25_terms"].strip())
        digest = hashlib.sha256(f"{config.EMBEDDING_MODEL}|{config.EMBEDDING_DIM}".encode())
        for i in self.ids:
            row = chunks[i]
            digest.update(f"\0{i}\0{row['file_name']}\0{row['bm25_terms']}".encode())
        path = os.path.join(cache_dir, f"dense_preprocessed_{digest.hexdigest()[:16]}.npy")
        if os.path.exists(path):
            self.matrix = np.load(path)
            return
        by_title: dict[str, list[str]] = {}
        for i in self.ids:
            title = os.path.splitext(chunks[i]["file_name"])[0]
            by_title.setdefault(title, []).append(i)
        vectors = {}
        for title, ids in by_title.items():
            vectors.update(zip(ids, embed_documents([chunks[i]["bm25_terms"] for i in ids], title=title)))
        self.matrix = np.asarray([vectors[i] for i in self.ids], dtype=np.float32)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, self.matrix)

    def search(self, query: str, top_k: int = config.DENSE_TOP_K) -> list[dict]:
        if not self.ids:
            return []
        vector = np.asarray(embed_query(" ".join(analyze(query)) or query), dtype=np.float32)
        scores = self.matrix @ vector     # both sides are L2-normalised
        top = np.argsort(scores)[::-1][:top_k]
        return [{"chunk_id": self.ids[i], "score": float(scores[i])} for i in top]
