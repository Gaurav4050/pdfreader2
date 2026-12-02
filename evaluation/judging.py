"""
Tools for documented, blind relevance judging.

    python -m evaluation.judging pool            # writes evaluation/judging_pool.csv
    python -m evaluation.judging kappa a.csv b.csv

pool: for every query, the union of the top files from dense, BM25 and hybrid
retrieval, plus the files already in ground_truth.json, in shuffled order with
no system names, ranks or current labels. Each annotator fills the `relevant`
column (1 or 0) in their own copy.

kappa: Cohen's kappa between two filled copies, and the disagreeing rows.
"""
import argparse
import csv
import json
import os
import random

import config

HERE = os.path.dirname(os.path.abspath(__file__))
POOL_PATH = os.path.join(HERE, "judging_pool.csv")
GT_PATH = os.path.join(os.path.dirname(HERE), "ground_truth.json")
POOL_DEPTH = 10
FIELDS = ["query", "file_id", "file_name", "link", "relevant"]


def build_pool(path: str = POOL_PATH):
    from corpus.dedup import load_duplicate_map
    from retrieval import bm25_index, hybrid

    if os.path.exists(path):
        raise SystemExit(f"{path} already exists; move it first so judgements are not overwritten.")
    with open(GT_PATH, encoding="utf-8") as f:
        items = json.load(f)
    dup = load_duplicate_map()
    names = {r["file_id"]: r["file_name"] for r in bm25_index.get_index(hybrid.milvus()).chunks.values()}
    rng = random.Random(config.SPLIT_SEED)
    rows = []
    for item in items:
        query = item["query"]
        cands = hybrid.candidates(query)
        pool = {dup.get(i, i) for i in item["relevant_file_ids"]}
        for alpha in (1.0, 0.0, config.ALPHA):
            result = hybrid.search(query, alpha, rerank=False, cands=cands, top_files=POOL_DEPTH)
            pool.update(f["file_id"] for f in result["files"])
        pool = sorted(pool)
        rng.shuffle(pool)
        rows += [{"query": query, "file_id": i, "file_name": names.get(i, ""),
                  "link": f"https://drive.google.com/file/d/{i}/view", "relevant": ""} for i in pool]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} query-file pairs for {len(items)} queries -> {path}")


def _read(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = row["relevant"].strip()
            if label not in ("0", "1"):
                raise SystemExit(f"{path}: 'relevant' must be 0 or 1 ({row['query']} / {row['file_id']})")
            out[(row["query"], row["file_id"])] = int(label)
    return out


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def report_kappa(path_a: str, path_b: str):
    a, b = _read(path_a), _read(path_b)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("The two files share no query-file pairs.")
    la, lb = [a[k] for k in keys], [b[k] for k in keys]
    print(f"pairs={len(keys)} unmatched={len(set(a) ^ set(b))}")
    print(f"agreement={sum(x == y for x, y in zip(la, lb)) / len(keys):.3f} kappa={cohen_kappa(la, lb):.3f}")
    for k in keys:
        if a[k] != b[k]:
            print(f"disagree: {k[0]} / {k[1]} (A={a[k]}, B={b[k]})")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pool")
    kappa = sub.add_parser("kappa")
    kappa.add_argument("a")
    kappa.add_argument("b")
    args = parser.parse_args()
    if args.cmd == "pool":
        from dotenv import load_dotenv
        load_dotenv()
        build_pool()
    else:
        report_kappa(args.a, args.b)


if __name__ == "__main__":
    main()
