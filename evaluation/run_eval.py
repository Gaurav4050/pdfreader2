"""
End-to-end evaluation.

    python -m evaluation.run_eval            # tune alpha on dev, evaluate on test
    python -m evaluation.run_eval --alpha 0.6  # skip tuning, use a fixed alpha

Steps
  1. Stratified split of ground_truth.json by query language (seed 42):
     10 English + 10 Hindi dev queries, the rest (45) are test. Saved to
     evaluation/split.json and reused on later runs.
  2. Ground-truth file IDs that were removed as duplicates are mapped to
     their canonical file.
  3. alpha is tuned on dev over 0.0..1.0 (step 0.1) with the fused ranking
     (before reranking), by mean nDCG@5; ties go to higher MRR@5, then to the
     alpha closest to 0.5.
  4. Test systems: dense (alpha=1), BM25 (alpha=0), hybrid (alpha*),
     hybrid + Gemini rerank (alpha*).
  5. Paired two-sided Wilcoxon signed-rank tests on per-query nDCG@5 and
     MRR@5, Holm-corrected within each metric, significance level 0.05.

Writes evaluation/results_v2.json with every per-query score, the config,
model names, run timestamp and the machine the evaluation client ran on.
"""
import argparse
import datetime as dt
import json
import os
import platform
import random
import subprocess
import sys

from scipy.stats import wilcoxon

import config
from corpus.dedup import load_duplicate_map
from evaluation.metrics import all_metrics
from preprocess.language import detect_language
from retrieval import hybrid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPLIT_PATH = os.path.join(HERE, "split.json")
OUT_PATH = os.path.join(HERE, "results_v2.json")
GT_PATH = os.path.join(ROOT, "ground_truth.json")

COMPARISONS = [
    ("hybrid_rerank", "dense"),
    ("hybrid_rerank", "bm25"),
    ("hybrid_rerank", "hybrid"),
    ("hybrid", "dense"),
]
TEST_METRICS = (f"nDCG@{config.EVAL_K}", f"MRR@{config.EVAL_K}")


# ---------------------------------------------------------------- data
def load_ground_truth():
    with open(GT_PATH, encoding="utf-8") as f:
        items = json.load(f)
    dup = load_duplicate_map()
    gt = {}
    for item in items:
        ids = [dup.get(i, i) for i in item["relevant_file_ids"]]
        gt[item["query"]] = list(dict.fromkeys(ids))
    return gt


def query_language(q):
    return "hi" if detect_language(q) in ("hi", "mixed") else "en"


def make_split(queries):
    if os.path.exists(SPLIT_PATH):
        with open(SPLIT_PATH, encoding="utf-8") as f:
            split = json.load(f)
        if set(split["dev"]) | set(split["test"]) == set(queries):
            return split
    rng = random.Random(config.SPLIT_SEED)
    dev, test = [], []
    for lang in ("en", "hi"):
        group = sorted(q for q in queries if query_language(q) == lang)
        rng.shuffle(group)
        dev += group[:config.DEV_PER_LANGUAGE]
        test += group[config.DEV_PER_LANGUAGE:]
    split = {"seed": config.SPLIT_SEED, "dev": dev, "test": test}
    with open(SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=1)
    return split


# ---------------------------------------------------------------- scoring
def file_ids(result):
    return [f["file_id"] for f in result["files"]]


def score(predicted, relevant):
    out = all_metrics(predicted, relevant, config.EVAL_K)
    out.update(all_metrics(predicted, relevant, config.EVAL_K_SECONDARY))
    return out


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, same order as input."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired_wilcoxon(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    if all(d == 0 for d in diffs):
        return 1.0
    return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


# ---------------------------------------------------------------- environment
def hardware():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["ram_gb"] = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30, 1)
        else:
            info["cpu"] = platform.processor()
            info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        pass
    return info


def config_snapshot():
    return {k: getattr(config, k) for k in dir(config)
            if k.isupper() and not k.startswith("_") and k != "FASTTEXT_LID_PATH"}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=None, help="skip tuning and use this alpha")
    args = parser.parse_args()

    started = dt.datetime.now(dt.timezone.utc)
    gt = load_ground_truth()
    split = make_split(list(gt))
    print(f"dev={len(split['dev'])} test={len(split['test'])}")

    # dense + BM25 candidates once per query; fusion is recomputed per alpha
    cands = {}
    for i, q in enumerate(split["dev"] + split["test"], 1):
        cands[q] = hybrid.candidates(q)
        print(f"candidates {i}/{len(gt)}", end="\r")
    print()

    # alpha tuning on dev
    k_ndcg, k_mrr = TEST_METRICS
    tuning = []
    for alpha in config.ALPHA_GRID:
        rows = [score(file_ids(hybrid.search(q, alpha, rerank=False, cands=cands[q],
                                             top_files=config.EVAL_K_SECONDARY)), gt[q])
                for q in split["dev"]]
        tuning.append({"alpha": alpha, k_ndcg: mean(rows, k_ndcg), k_mrr: mean(rows, k_mrr)})
    if args.alpha is not None:
        best_alpha = args.alpha
    else:
        best = max(tuning, key=lambda t: (round(t[k_ndcg], 6), round(t[k_mrr], 6), -abs(t["alpha"] - 0.5)))
        best_alpha = best["alpha"]
    print(f"alpha* = {best_alpha}")

    # test
    systems = {
        "dense": dict(alpha=1.0, rerank=False),
        "bm25": dict(alpha=0.0, rerank=False),
        "hybrid": dict(alpha=best_alpha, rerank=False),
        "hybrid_rerank": dict(alpha=best_alpha, rerank=True),
    }
    per_query = {name: [] for name in systems}
    for i, q in enumerate(split["test"], 1):
        for name, kw in systems.items():
            predicted = file_ids(hybrid.search(q, cands=cands[q],
                                               top_files=config.EVAL_K_SECONDARY, **kw))
            per_query[name].append({"query": q, "lang": query_language(q),
                                    "relevant": gt[q], "predicted": predicted,
                                    **score(predicted, gt[q])})
        print(f"test {i}/{len(split['test'])}", end="\r")
    print()

    metric_keys = [k for k in per_query["dense"][0] if "@" in k]
    summary = {}
    for name, rows in per_query.items():
        summary[name] = {"all": {k: round(mean(rows, k), 4) for k in metric_keys}}
        for lang in ("en", "hi"):
            sub = [r for r in rows if r["lang"] == lang]
            summary[name][lang] = {k: round(mean(sub, k), 4) for k in metric_keys}
            summary[name][lang]["n"] = len(sub)

    significance = []
    for metric in TEST_METRICS:
        raw = [paired_wilcoxon([r[metric] for r in per_query[a]], [r[metric] for r in per_query[b]])
               for a, b in COMPARISONS]
        for (a, b), p, p_adj in zip(COMPARISONS, raw, holm(raw)):
            significance.append({
                "metric": metric, "system": a, "baseline": b,
                "mean_diff": round(mean(per_query[a], metric) - mean(per_query[b], metric), 4),
                "p": round(p, 5), "p_holm": round(p_adj, 5),
                "significant": p_adj < config.SIGNIFICANCE_LEVEL,
            })

    output = {
        "run": {"started_utc": started.isoformat(), "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "hardware_eval_client": hardware()},
        "models": {"embedding": config.EMBEDDING_MODEL, "embedding_dim": config.EMBEDDING_DIM,
                   "reranker": config.RERANK_MODEL, "ocr": config.OCR_MODEL},
        "config": config_snapshot(),
        "split": {"dev": len(split["dev"]), "test": len(split["test"]), "seed": split["seed"]},
        "alpha_tuning_dev": tuning,
        "alpha": best_alpha,
        "summary_test": summary,
        "significance": significance,
        "per_query_test": per_query,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=1)

    print(json.dumps({"alpha": best_alpha, "test": {n: s["all"] for n, s in summary.items()},
                      "significance": significance}, indent=1, ensure_ascii=False))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
