"""
Single source of truth for every pipeline setting reported in the paper.

Change values here, never inline in modules, so the reported configuration and
the code that produced the numbers cannot drift apart. Most values can be
overridden with an environment variable of the same name.
"""
import os


def _env(name, default, cast=str):
    value = os.getenv(name)
    return cast(value) if value not in (None, "") else default


# ---------------------------------------------------------------- Models
# Only non-deprecated model IDs (checked against the Gemini deprecations page
# on 2026-12-01). gemini-3.5-flash is deprecated and silently routed to
# gemini-3.6-flash, so 3.6 is named explicitly to keep the reported model true.
FLASH_MODEL = _env("FLASH_MODEL", "gemini-3.6-flash")
FLASH_LITE_MODEL = _env("FLASH_LITE_MODEL", "gemini-3.5-flash-lite")

OCR_MODEL = _env("OCR_MODEL", FLASH_MODEL)
OCR_FALLBACK_MODEL = _env("OCR_FALLBACK_MODEL", FLASH_LITE_MODEL)
RERANK_MODEL = _env("RERANK_MODEL", FLASH_MODEL)
SUMMARY_MODEL = _env("SUMMARY_MODEL", FLASH_MODEL)

# Gemini 3.x: temperature/top_p/top_k are deprecated and ignored; thinking
# level is the control. gemini-3.6-flash accepts "medium" or "high";
# gemini-3.5-flash-lite also accepts "minimal".
FLASH_THINKING = "medium"
FLASH_LITE_THINKING = "minimal"
OCR_MEDIA_RESOLUTION = "MEDIA_RESOLUTION_HIGH"   # small Devanagari matras need it

# gemini-embedding-001 is deprecated (shutdown 2028-05-14); gemini-embedding-2
# replaces it. It has no task_type field; the task goes in a text prefix.
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIM = _env("EMBEDDING_DIM", 768, int)
EMBED_BATCH_SIZE = 50           # texts per embed_content call
EMBED_QUERY_PREFIX = "task: search result | query: "
EMBED_DOC_PREFIX = "title: {title} | text: "

LLM_MAX_RETRIES = 3             # per model; backoff 2s, 4s, 8s (bounded, ~15s max)
LLM_MAX_CONCURRENCY = _env("LLM_MAX_CONCURRENCY", 16, int)   # all Gemini calls, process-wide

# ---------------------------------------------------------------- OCR
# Every page of every PDF is rendered and OCR'd; the PDF text layer is never
# trusted (legacy fonts such as Kruti Dev make it garbage). Per-page chain:
#   1. OCR_MODEL (Gemini 3.6 Flash)           up to LLM_MAX_RETRIES tries
#   2. OCR_FALLBACK_MODEL (3.5 Flash-Lite)    up to LLM_MAX_RETRIES tries
#   3. Tesseract hin+eng                      only if the binary + hin data exist
#   4. page recorded as "failed" (never silently dropped)
OCR_DPI = 300
OCR_PAGE_WORKERS = _env("OCR_PAGE_WORKERS", 8, int)
TESSERACT_LANGS = "hin+eng"
TESSERACT_CONFIG = "--oem 1 --psm 6"
OCR_BLANK_MARKER = "[[BLANK_PAGE]]"

# ---------------------------------------------------------------- Preprocessing
CHUNK_TOKENS = 400              # target chunk length in IndicNLP word tokens
CHUNK_OVERLAP = 0.15            # 15% overlap between consecutive chunks
MIN_CHUNK_TOKENS = 20           # trailing fragments shorter than this are merged back

# Language ID: share of letters in each script.
MIXED_SCRIPT_THRESHOLD = 0.20   # both scripts >= 20% -> code-mixed
FASTTEXT_LID_PATH = _env("FASTTEXT_LID_PATH", "")   # optional lid.176.ftz

# ---------------------------------------------------------------- Deduplication
MINHASH_PERM = 128
MINHASH_SHINGLE = 5             # word 5-grams
NEAR_DUP_THRESHOLD = 0.9        # estimated Jaccard similarity

# ---------------------------------------------------------------- Milvus
COLLECTION = _env("MILVUS_COLLECTION", "pdf_chunks_v2")
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 128
METRIC = "COSINE"

# ---------------------------------------------------------------- Retrieval
DENSE_TOP_K = 50                # candidates from Milvus
BM25_TOP_K = 50                 # candidates from BM25
BM25_K1 = 1.5
BM25_B = 0.75
ALPHA = _env("HYBRID_ALPHA", 0.5, float)    # set to the tuned value after run_eval
ALPHA_GRID = [round(i / 10, 1) for i in range(11)]   # 0.0 .. 1.0 step 0.1
FUSED_TOP_K = 50                # fused candidate list
RERANK_DEPTH = 20               # N: chunks scored by the Gemini reranker
RERANK_WORKERS = 10
TOP_FILES = 5                   # files returned per query

# ---------------------------------------------------------------- Evaluation
EVAL_K = 5
EVAL_K_SECONDARY = 10
DEV_PER_LANGUAGE = 10           # 10 en + 10 hi dev queries, rest are test
SPLIT_SEED = 42
SIGNIFICANCE_LEVEL = 0.05
