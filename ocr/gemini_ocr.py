"""
Page-level OCR for every PDF, with a real per-page fallback chain.

Every page is rendered at OCR_DPI (grayscale PNG) and sent as an image. The
PDF's own text layer is never used: legacy fonts (Kruti Dev and similar) map
Devanagari glyphs to Latin code points, so that layer is garbage even when it
"looks" readable, and sending the page as a PDF would hand it to the model.

Per page, the next step runs only if the previous one failed:
  1. OCR_MODEL            (gemini-3.6-flash, high media resolution)
  2. OCR_FALLBACK_MODEL   (gemini-3.5-flash-lite)
  3. Tesseract hin+eng    (only if the binary and Hindi data are installed;
                           checked once at start-up and logged loudly if not)
  4. "failed"             (page left empty and counted, never silently dropped)

A page the model reports as blank is accepted as blank and does not fall back.
Each Gemini step makes at most LLM_MAX_RETRIES attempts with bounded backoff,
so one bad page cannot stall a document for minutes. Pages run in parallel
(OCR_PAGE_WORKERS) under the process-wide Gemini concurrency cap.
"""
import io
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor

import fitz  # PyMuPDF
from google.genai import types
from PIL import Image

import config
from utils.llm_client import TextGenerator

logger = logging.getLogger(__name__)

OCR_PROMPT = (
    "You are an OCR engine. Transcribe all text on the page image exactly as printed.\n"
    "- Output plain UTF-8 text only, with no commentary or markdown.\n"
    "- Write Hindi in Unicode Devanagari and English in Latin script, exactly as they "
    "appear. Do not translate, transliterate, summarise or correct anything.\n"
    "- Keep the reading order. Separate paragraphs with one blank line.\n"
    "- Write tables row by row, with cells separated by ' | '.\n"
    "- Write equations and formulas in plain text.\n"
    "- Leave out running page headers, footers and page numbers.\n"
    f"- If the page has no text at all, output exactly {config.OCR_BLANK_MARKER}"
)


def _tesseract_status() -> tuple[bool, str]:
    if not shutil.which("tesseract"):
        return False, "tesseract binary not found"
    try:
        import pytesseract
        langs = set(pytesseract.get_languages(config=""))
    except Exception as e:
        return False, f"pytesseract unusable: {e}"
    missing = set(config.TESSERACT_LANGS.split("+")) - langs
    if missing:
        return False, f"tesseract language data missing: {sorted(missing)}"
    return True, "ok"


class PDFOCR:
    def __init__(self, api_key: str | None = None):
        self.models = [
            (config.OCR_MODEL, TextGenerator(api_key, config.OCR_MODEL, OCR_PROMPT,
                                             config.OCR_MEDIA_RESOLUTION)),
            (config.OCR_FALLBACK_MODEL, TextGenerator(api_key, config.OCR_FALLBACK_MODEL, OCR_PROMPT,
                                                      config.OCR_MEDIA_RESOLUTION)),
        ]
        self.tesseract_ok, reason = _tesseract_status()
        if not self.tesseract_ok:
            logger.warning(f"Tesseract fallback DISABLED ({reason}). Pages that fail on both "
                           "Gemini models will be recorded as failed. Install with: "
                           "brew install tesseract tesseract-lang  |  apt install tesseract-ocr tesseract-ocr-hin")

    @staticmethod
    def render_pages(pdf_path: str) -> list[bytes]:
        with fitz.open(pdf_path) as doc:
            return [page.get_pixmap(dpi=config.OCR_DPI, colorspace=fitz.csGRAY).tobytes("png")
                    for page in doc]

    @staticmethod
    def _gemini(model: TextGenerator, png: bytes) -> str:
        text = model.run([types.Part.from_bytes(data=png, mime_type="image/png"),
                          "Transcribe this page."]).strip()
        if not text:
            raise RuntimeError("empty transcription")
        return text

    @staticmethod
    def _tesseract(png: bytes) -> str:
        import pytesseract
        return pytesseract.image_to_string(
            Image.open(io.BytesIO(png)), lang=config.TESSERACT_LANGS, config=config.TESSERACT_CONFIG
        ).strip()

    def _page(self, args) -> tuple[str, str]:
        index, png = args
        for name, model in self.models:
            try:
                text = self._gemini(model, png)
                if text == config.OCR_BLANK_MARKER:
                    return "", "blank"
                return text.replace(config.OCR_BLANK_MARKER, "").strip(), name
            except Exception as e:
                logger.warning(f"Page {index + 1}: {name} failed ({e})")
        if self.tesseract_ok:
            try:
                text = self._tesseract(png)
                if text:
                    return text, "tesseract"
                logger.warning(f"Page {index + 1}: tesseract returned no text")
            except Exception as e:
                logger.error(f"Page {index + 1}: tesseract failed ({e})")
        logger.error(f"Page {index + 1}: all OCR methods failed")
        return "", "failed"

    def extract(self, pdf_path: str) -> tuple[str, dict]:
        """Return (full text, {method: page_count}) e.g. {'gemini-3.6-flash': 11, 'blank': 1}."""
        pages = self.render_pages(pdf_path)
        with ThreadPoolExecutor(max_workers=config.OCR_PAGE_WORKERS) as pool:
            results = list(pool.map(self._page, enumerate(pages)))
        stats: dict[str, int] = {}
        for _, method in results:
            stats[method] = stats.get(method, 0) + 1
        if stats.get("failed"):
            logger.error(f"{pdf_path}: {stats['failed']}/{len(pages)} pages failed OCR")
        return "\n\n".join(t for t, _ in results if t), stats
