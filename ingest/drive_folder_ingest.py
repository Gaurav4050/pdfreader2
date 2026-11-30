"""
Google Drive folder ingestion (v2).

Per PDF:
  1. download
  2. exact duplicate check (SHA-256)            -> skip, record as duplicate
  3. OCR of every page: Gemini 3.6 Flash -> 3.5 Flash-Lite -> Tesseract
  4. near-duplicate check (MinHash, Jaccard >= 0.9) -> skip, record as duplicate
  5. normalise, sentence-aware chunking (~400 tokens, 15% overlap)
  6. per-chunk language ID and BM25 terms
  7. gemini-embedding-2 document embeddings (768-d, normalised) -> Milvus

Already ingested file IDs are skipped, so a run can be resumed.
"""
import base64
import logging
import os
import re

from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from corpus.dedup import CorpusRegistry, minhash, sha256_file
from ocr.gemini_ocr import PDFOCR
from preprocess.analyzer import analyze, normalize
from preprocess.chunker import chunk_text
from preprocess.language import detect_language
from retrieval import bm25_index
from retrieval.embeddings import embed_documents
from vectorstore.milvus_client import MAX_CHUNK_CHARS, MilvusClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TEMP_DIR = "temp_pdfs"
os.makedirs(TEMP_DIR, exist_ok=True)


# -------------------------------------------------
# Google Drive API
# -------------------------------------------------
class GoogleDriveAPIClient:
    def __init__(self, service_account_path=None, api_key=None):
        if service_account_path and os.path.exists(service_account_path):
            creds = Credentials.from_service_account_file(
                service_account_path,
                scopes=["https://www.googleapis.com/auth/drive.readonly"],
            )
            self.service = build("drive", "v3", credentials=creds)
        elif api_key:
            self.service = build("drive", "v3", developerKey=api_key)
        else:
            raise ValueError("Need service_account_path or api_key")

    def extract_folder_id(self, folder_url):
        for p in (r"/folders/([a-zA-Z0-9_-]+)", r"id=([a-zA-Z0-9_-]+)"):
            m = re.search(p, folder_url)
            if m:
                return m.group(1)
        return None

    def list_files_in_folder(self, folder_id, mime_type="application/pdf"):
        """All PDFs in the folder, following pagination, in a stable order."""
        files, token = [], None
        q = f"'{folder_id}' in parents and mimeType='{mime_type}' and trashed=false"
        while True:
            res = self.service.files().list(
                q=q, fields="nextPageToken, files(id,name)", pageSize=1000,
                orderBy="createdTime", pageToken=token,
            ).execute()
            files.extend(res.get("files", []))
            token = res.get("nextPageToken")
            if not token:
                return files

    def download_file(self, file_id, dest_path):
        try:
            req = self.service.files().get_media(fileId=file_id)
            with open(dest_path, "wb") as f:
                downloader = MediaIoBaseDownload(f, req)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            return dest_path
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return None


def get_service_account_path():
    key_b64 = os.environ.get("GCP_KEY")
    key_path = "/tmp/gcp-key.json"  # writable on Render
    if key_b64:
        with open(key_path, "wb") as f:
            f.write(base64.b64decode(key_b64))
    return key_path


# -------------------------------------------------
# Ingestion
# -------------------------------------------------
def build_rows(file_id: str, file_name: str, text: str) -> list[dict]:
    chunks = [c[:MAX_CHUNK_CHARS] for c in chunk_text(normalize(text))]
    if not chunks:
        return []
    title = os.path.splitext(file_name)[0]
    vectors = embed_documents(chunks, title=title)
    return [
        {
            "chunk_id": f"{file_id}:{i:04d}",
            "file_id": file_id,
            "file_name": file_name[:1024],
            "lang": detect_language(chunk),
            "chunk": chunk,
            "bm25_terms": " ".join(analyze(chunk))[:MAX_CHUNK_CHARS],
            "embedding": vector,
        }
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]


def ingest_pdf(path, file_id, file_name, ocr, milvus, registry) -> str:
    sha = sha256_file(path)
    canonical = registry.exact_duplicate_of(sha)
    if canonical:
        registry.add_duplicate(file_id, file_name, canonical, "exact")
        return f"exact duplicate of {canonical}"

    text, ocr_stats = ocr.extract(path)
    if not text.strip():
        return f"no text (OCR pages: {ocr_stats})"

    m = minhash(normalize(text))
    near = registry.near_duplicate_of(m)
    if near:
        registry.add_duplicate(file_id, file_name, near[0], "near", near[1])
        return f"near duplicate of {near[0]} (J={near[1]:.3f})"

    rows = build_rows(file_id, file_name, text)
    milvus.insert(rows)
    registry.add_file(file_id, file_name, sha, m, chunks=len(rows), ocr_pages=ocr_stats)
    return f"{len(rows)} chunks, OCR pages {ocr_stats}"


def ingest_from_drive_folder_enhanced(folder_url, service_account_path=None, api_key=None):
    logger.info(f"Starting ingestion from: {folder_url}")
    service_account_path = service_account_path or get_service_account_path()

    drive = GoogleDriveAPIClient(service_account_path, api_key)
    ocr = PDFOCR()
    milvus = MilvusClient()
    registry = CorpusRegistry()

    folder_id = drive.extract_folder_id(folder_url)
    if not folder_id:
        raise ValueError("Invalid folder URL")

    files = drive.list_files_in_folder(folder_id)
    logger.info(f"{len(files)} PDFs found")
    summary = {"ingested": 0, "duplicates": 0, "skipped": 0, "failed": 0}

    for i, f in enumerate(files, 1):
        file_id, file_name = f["id"], f["name"]
        if registry.is_known(file_id) or milvus.has_file(file_id):
            summary["skipped"] += 1
            continue

        path = os.path.join(TEMP_DIR, f"{file_id}.pdf")
        try:
            if not drive.download_file(file_id, path):
                summary["failed"] += 1
                continue
            outcome = ingest_pdf(path, file_id, file_name, ocr, milvus, registry)
            key = "duplicates" if "duplicate" in outcome else (
                "failed" if outcome.startswith("no text") else "ingested")
            summary[key] += 1
            logger.info(f"[{i}/{len(files)}] {file_name}: {outcome}")
        except Exception as e:
            summary["failed"] += 1
            logger.error(f"[{i}/{len(files)}] {file_name}: {e}")
        finally:
            if os.path.exists(path):
                os.remove(path)

    bm25_index.invalidate()
    logger.info(f"Ingestion completed: {summary}")
    return summary


if __name__ == "__main__":
    import sys
    ingest_from_drive_folder_enhanced(
        folder_url=sys.argv[1],
        service_account_path=sys.argv[2] if len(sys.argv) > 2 else None,
    )
