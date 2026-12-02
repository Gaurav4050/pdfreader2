"""File-level ranking metrics with binary relevance."""
import math


def precision_at_k(predicted, relevant, k):
    return sum(p in relevant for p in predicted[:k]) / k


def recall_at_k(predicted, relevant, k):
    return sum(p in relevant for p in predicted[:k]) / len(relevant) if relevant else 0.0


def ndcg_at_k(predicted, relevant, k):
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(predicted[:k]) if p in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def mrr_at_k(predicted, relevant, k):
    for i, p in enumerate(predicted[:k]):
        if p in relevant:
            return 1 / (i + 1)
    return 0.0


def average_precision_at_k(predicted, relevant, k):
    """AP@k, normalised by min(|relevant|, k); its mean over queries is MAP@k."""
    hits, total = 0, 0.0
    for i, p in enumerate(predicted[:k]):
        if p in relevant:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(relevant), k) if relevant else 0.0


def all_metrics(predicted, relevant, k):
    relevant = set(relevant)
    return {
        f"P@{k}": precision_at_k(predicted, relevant, k),
        f"R@{k}": recall_at_k(predicted, relevant, k),
        f"AP@{k}": average_precision_at_k(predicted, relevant, k),
        f"nDCG@{k}": ndcg_at_k(predicted, relevant, k),
        f"MRR@{k}": mrr_at_k(predicted, relevant, k),
    }
