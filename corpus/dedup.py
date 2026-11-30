"""
Corpus registry and duplicate detection.

- Exact duplicates: SHA-256 of the downloaded PDF bytes.
- Near duplicates: MinHash (128 permutations) over word 5-gram shingles of the
  OCR text, with LSH at an estimated Jaccard threshold of 0.9.

The first file seen is kept as canonical; later copies are skipped and
recorded in `duplicates` so evaluation can map ground-truth IDs onto the
canonical file. The registry is a JSON file so runs are resumable.
"""
import hashlib
import json
import os
import re

from datasketch import MinHash, MinHashLSH

import config

MINHASH_SCHEME = "affine32"     # datasketch >= 2.0 default; stored with each signature
REGISTRY_PATH = os.getenv("CORPUS_REGISTRY", os.path.join("data", "corpus_registry.json"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def minhash(text: str) -> MinHash:
    words = re.findall(r"\w+", text.lower())
    n = config.MINHASH_SHINGLE
    shingles = {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}
    m = MinHash(num_perm=config.MINHASH_PERM, scheme=MINHASH_SCHEME)
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


class CorpusRegistry:
    def __init__(self, path: str = REGISTRY_PATH):
        self.path = path
        self.data = {"files": {}, "duplicates": {}}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        self.by_sha = {v["sha256"]: fid for fid, v in self.data["files"].items()}
        self.lsh = MinHashLSH(threshold=config.NEAR_DUP_THRESHOLD, num_perm=config.MINHASH_PERM)
        self.signatures = {}
        for fid, v in self.data["files"].items():
            if v.get("minhash"):
                m = MinHash(num_perm=config.MINHASH_PERM, hashvalues=v["minhash"],
                            scheme=v.get("minhash_scheme", MINHASH_SCHEME))
                self.lsh.insert(fid, m)
                self.signatures[fid] = m

    def is_known(self, file_id: str) -> bool:
        return file_id in self.data["files"] or file_id in self.data["duplicates"]

    def exact_duplicate_of(self, sha: str) -> str | None:
        return self.by_sha.get(sha)

    def near_duplicate_of(self, m: MinHash) -> tuple[str, float] | None:
        best = None
        for fid in self.lsh.query(m):
            sim = m.jaccard(self.signatures[fid])
            if sim >= config.NEAR_DUP_THRESHOLD and (best is None or sim > best[1]):
                best = (fid, sim)
        return best

    def add_file(self, file_id, file_name, sha, m: MinHash, **info):
        self.data["files"][file_id] = {
            "name": file_name, "sha256": sha,
            "minhash": [int(x) for x in m.hashvalues], "minhash_scheme": m.scheme, **info,
        }
        self.by_sha[sha] = file_id
        self.lsh.insert(file_id, m)
        self.signatures[file_id] = m
        self.save()

    def add_duplicate(self, file_id, file_name, canonical_id, kind, similarity=1.0):
        self.data["duplicates"][file_id] = {
            "name": file_name, "canonical": canonical_id,
            "kind": kind, "similarity": round(similarity, 4),
        }
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)


def load_duplicate_map(path: str = REGISTRY_PATH) -> dict[str, str]:
    """{duplicate_file_id: canonical_file_id}; empty if no registry yet."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {k: v["canonical"] for k, v in json.load(f).get("duplicates", {}).items()}
