"""
Pointwise Gemini reranker. RERANK_PROMPT is the exact prompt for Appendix A.

The top RERANK_DEPTH (N) fused candidates are each scored 0-100 by the model
(gemini-3.6-flash, thinking level "medium"; Gemini 3.x ignores temperature).
No lexical boost is added on top of the model score.
"""
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import config
from utils.llm_client import TextGenerator

logger = logging.getLogger(__name__)

RERANK_PROMPT = (
    "You are a domain expert ranking how well a content chunk answers a given user query. "
    "The query and the content may be in Hindi, English or a mix of both; judge meaning, "
    "not language.\n"
    "Give a score between 0 and 100 based on relevance, clarity, completeness, and accuracy.\n\n"
    "Scoring Guide:\n"
    "- 100: Exact and complete answer. Highly relevant with key query terms clearly addressed.\n"
    "- 70-99: Mostly relevant. Key terms are present but may lack full context.\n"
    "- 40-69: Partially relevant. Mentions some related ideas but lacks clarity or depth.\n"
    "- 10-39: Slightly relevant. Vague overlap with the query.\n"
    "- 0-9: Completely irrelevant.\n\n"
    "Only return a single integer score between 0 and 100 with no explanation or extra text.\n\n"
    "Query:\n{query}\n\n"
    "Content:\n{content}\n\n"
    "Score (0-100):"
)

_SCORE = re.compile(r"\d{1,3}")


def parse_score(text: str) -> int | None:
    match = _SCORE.search(text or "")
    return max(0, min(int(match.group()), 100)) if match else None


def rerank_chunk(query: str, chunk: dict, model) -> dict:
    scored = dict(chunk)
    try:
        score = parse_score(model.run(RERANK_PROMPT.format(query=query, content=chunk["chunk"])))
    except Exception as e:
        logger.warning(f"Rerank failed for {chunk.get('chunk_id')}: {e}")
        score = None
    # failed calls keep their place below every scored chunk, ordered by fused score
    scored["rerank_score"] = -1 if score is None else score
    return scored


def rerank_results_with_model_parallel(query: str, results: list[dict], api_key: str,
                                       depth: int = config.RERANK_DEPTH,
                                       max_workers: int = config.RERANK_WORKERS) -> list[dict]:
    """Rerank the first `depth` results; the rest keep their fused order below them."""
    head, tail = results[:depth], results[depth:]
    model = TextGenerator(api_key, model=config.RERANK_MODEL)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        scored = list(pool.map(lambda c: rerank_chunk(query, c, model), head))
    scored.sort(key=lambda c: (c["rerank_score"], c["fused_score"]), reverse=True)
    return scored + tail
