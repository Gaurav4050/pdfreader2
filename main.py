import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

import config  # noqa: E402
from evaluation.metrics import all_metrics  # noqa: E402
from ingest.drive_folder_ingest import ingest_from_drive_folder_enhanced  # noqa: E402
from retrieval import hybrid  # noqa: E402
from utils.summarize_keyword_results_with_model import summarize_keyword_results_with_model  # noqa: E402
from utils.summarize_results_with_model import summarize_results_with_model  # noqa: E402

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestRequest(BaseModel):
    folder_url: str


class QueryRequest(BaseModel):
    query: str
    mode: Literal["conceptual", "keyword"] = "conceptual"


def _api_key():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not set in environment variables.")
    return key


@app.post("/ingest-drive-folder")
def ingest_drive_folder(req: IngestRequest):
    try:
        summary = ingest_from_drive_folder_enhanced(req.folder_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "success", "summary": summary}


@app.post("/semantic-search")
def semantic_search(req: QueryRequest):
    api_key = _api_key()
    try:
        result = hybrid.search(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")
    if not result["chunks"]:
        raise HTTPException(status_code=404, detail="No results found.")

    top_files = result["files"]
    if req.mode == "conceptual":
        summary = summarize_results_with_model(req.query, top_files, api_key)
    else:
        summary = summarize_keyword_results_with_model(
            req.query, result["chunks"][:config.RERANK_DEPTH], api_key)

    return {"query": req.query, "summary": summary, "results": top_files}


@app.get("/evaluation-results")
async def get_evaluation_results():
    """Latest output of `python -m evaluation.run_eval`."""
    file_path = Path("evaluation/results_v2.json")
    if not file_path.exists():
        return {"error": "No evaluation run yet. Run: python -m evaluation.run_eval"}
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- ad-hoc evaluation
def get_predicted_file_ids(query: str) -> List[str]:
    return [f["file_id"] for f in hybrid.search(query)["files"]]


executor = ThreadPoolExecutor(max_workers=4)


async def process_query(query: str, expected_ids: List[str]):
    try:
        loop = asyncio.get_running_loop()
        predicted = await loop.run_in_executor(executor, get_predicted_file_ids, query)
        k = config.EVAL_K
        m = all_metrics(predicted, expected_ids, k)
        score_per_id = [1 if e in predicted else 0 for e in expected_ids]
        hits, ap = 0, 0.0
        for i, p in enumerate(predicted[:k]):
            if p in expected_ids:
                hits += 1
                ap += hits / (i + 1)
        ap = ap / min(len(expected_ids), k) if expected_ids else 0.0
        # field names kept as the frontend (model-analysis page) expects them
        return {
            "query": query, "expected": expected_ids, "predicted": predicted,
            "score_per_id": score_per_id,
            "average_score": round(sum(score_per_id) / len(score_per_id), 3) if score_per_id else 0,
            "precision": round(m[f"P@{k}"], 3),
            "recall": round(m[f"R@{k}"], 3),
            "average_precision": round(ap, 3),
            "reciprocal_rank": round(m[f"MRR@{k}"], 3),
            "ndcg": round(m[f"nDCG@{k}"], 3),
        }
    except Exception as e:
        return {"query": query, "expected": expected_ids, "error": str(e)}


@app.post("/evaluate-excel")
async def evaluate_excel(file: UploadFile = File(...)):
    """Quick check on an uploaded sheet (columns: query, expected_ids).
    Paper numbers come from `python -m evaluation.run_eval`, not from here."""
    df = pd.read_excel(file.file, engine="openpyxl")
    if "query" not in df.columns or "expected_ids" not in df.columns:
        raise HTTPException(status_code=400, detail="Excel must have 'query' and 'expected_ids' columns")

    tasks = []
    for _, row in df.iterrows():
        expected = [e.strip() for e in str(row["expected_ids"]).split(",") if e.strip()]
        tasks.append(process_query(str(row["query"]), expected))
    results = await asyncio.gather(*tasks)

    ok = [r for r in results if "error" not in r]

    def avg(key):
        return round(sum(r[key] for r in ok) / len(ok), 3) if ok else 0

    overall = {
        "overall_average_score": avg("average_score"),
        "precision": avg("precision"),
        "recall": avg("recall"),
        "MAP": avg("average_precision"),
        "MRR": avg("reciprocal_rank"),
        "NDCG": avg("ndcg"),
    }
    return {"overall_metrics": overall, "details": results}
