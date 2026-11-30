# llm_client.py — single Gemini client (google-genai SDK).
import logging
import os
import random
import threading
import time

from google import genai
from google.genai import types

import config

logger = logging.getLogger(__name__)

_client = None
_client_lock = threading.Lock()
# Caps in-flight Gemini calls across OCR, embedding, reranking and summaries,
# so a big PDF or a parallel eval cannot burst into rate limits.
_slots = threading.BoundedSemaphore(config.LLM_MAX_CONCURRENCY)


def client(api_key: str | None = None) -> genai.Client:
    global _client
    with _client_lock:
        if _client is None:
            key = api_key or os.getenv("GEMINI_API_KEY")
            if not key:
                raise ValueError("GEMINI_API_KEY not found in environment.")
            _client = genai.Client(api_key=key)
        return _client


def with_retries(fn, *args, retries=config.LLM_MAX_RETRIES, **kwargs):
    """Run fn with bounded exponential backoff (2s, 4s, ...) plus jitter."""
    for attempt in range(retries):
        try:
            with _slots:
                return fn(*args, **kwargs)
        except Exception as e:  # SDK raises several types for 429/5xx/blocked
            if attempt == retries - 1:
                raise
            delay = 2 ** (attempt + 1) + random.random()
            logger.warning(f"Gemini call failed ({e}); retry {attempt + 2}/{retries} in {delay:.1f}s")
            time.sleep(delay)


def thinking_for(model: str) -> str:
    return config.FLASH_LITE_THINKING if "lite" in model else config.FLASH_THINKING


class TextGenerator:
    def __init__(self, api_key: str | None = None, model: str = config.SUMMARY_MODEL,
                 system_instruction: str | None = None, media_resolution: str | None = None):
        self.model = model
        self._client = client(api_key)
        self._config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_for(model)),
            media_resolution=media_resolution,
        )

    def run(self, contents) -> str:
        """contents: a string or a list of strings / types.Part. Returns the text."""
        response = with_retries(self._client.models.generate_content,
                                model=self.model, contents=contents, config=self._config)
        text = response.text  # None when the candidate was blocked
        if text is None:
            reason = response.candidates[0].finish_reason if response.candidates else "no candidates"
            raise RuntimeError(f"empty response ({reason})")
        return text
