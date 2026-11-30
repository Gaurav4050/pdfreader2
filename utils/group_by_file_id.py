from collections import defaultdict

import config


def group_by_file_id(results: list, top_n: int = config.TOP_FILES, score_key: str | None = None):
    """
    Rank files by their best chunk (MaxP). `results` must already be in final
    rank order (best first); a file's rank is the rank of its best chunk.
    """
    grouped = defaultdict(list)
    order = []
    for rank, result in enumerate(results):
        if result["file_id"] not in grouped:
            order.append(result["file_id"])
        grouped[result["file_id"]].append({**result, "rank": rank + 1})

    return [
        {
            "file_id": file_id,
            "file_name": grouped[file_id][0].get("file_name"),
            "best_rank": grouped[file_id][0]["rank"],
            "score": grouped[file_id][0].get(score_key) if score_key else None,
            "top_chunks": grouped[file_id][:2],
        }
        for file_id in order[:top_n]
    ]
