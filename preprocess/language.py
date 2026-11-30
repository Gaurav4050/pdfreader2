"""
Language identification for chunks and queries.

1. Script ratio: share of Devanagari vs Latin letters.
   - both scripts >= MIXED_SCRIPT_THRESHOLD   -> "mixed" (code-mixed)
   - Devanagari dominant                      -> "hi"
   - Latin dominant                           -> step 2
2. Latin text is checked for Romanised Hindi with fastText lid.176 when
   FASTTEXT_LID_PATH is set, otherwise with a function-word lexicon.
   Romanised Hindi                            -> "hi-Latn", else "en".
"""
import logging
import re

import config

logger = logging.getLogger(__name__)

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")

# High-frequency Hindi function words as they are usually romanised.
ROMAN_HINDI_WORDS = {
    "hai", "hain", "ho", "tha", "thi", "the", "kya", "kyon", "kyu", "kyun", "kaise",
    "kaun", "kab", "kahan", "nahi", "nahin", "ka", "ki", "ke", "ko", "se", "me",
    "mein", "par", "aur", "ya", "bhi", "to", "hi", "yeh", "ye", "woh", "vo", "wo",
    "kuch", "sab", "liye", "jab", "tab", "agar", "lekin", "matlab", "batao",
    "samjhao", "kitna", "kitne", "wala", "wali", "wale", "hota", "hoti", "hote",
}
ROMAN_HINDI_MIN_HITS = 2
ROMAN_HINDI_MIN_SHARE = 0.15

_fasttext_model = None
_fasttext_loaded = False


def _fasttext():
    global _fasttext_model, _fasttext_loaded
    if not _fasttext_loaded:
        _fasttext_loaded = True
        if config.FASTTEXT_LID_PATH:
            try:
                import fasttext
                _fasttext_model = fasttext.load_model(config.FASTTEXT_LID_PATH)
            except Exception as e:
                logger.warning(f"fastText LID unavailable, using lexicon: {e}")
    return _fasttext_model


def script_shares(text: str) -> tuple[float, float]:
    deva = len(DEVANAGARI.findall(text))
    latin = len(LATIN.findall(text))
    total = deva + latin
    if total == 0:
        return 0.0, 0.0
    return deva / total, latin / total


def is_romanised_hindi(text: str) -> bool:
    model = _fasttext()
    if model is not None:
        labels, probs = model.predict(text.replace("\n", " "), k=1)
        return labels[0] == "__label__hi" and probs[0] >= 0.5
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return False
    hits = sum(w in ROMAN_HINDI_WORDS for w in words)
    return hits >= ROMAN_HINDI_MIN_HITS and hits / len(words) >= ROMAN_HINDI_MIN_SHARE


def detect_language(text: str) -> str:
    deva, latin = script_shares(text)
    if deva == 0 and latin == 0:
        return "unknown"
    if deva >= config.MIXED_SCRIPT_THRESHOLD and latin >= config.MIXED_SCRIPT_THRESHOLD:
        return "mixed"
    if deva > latin:
        return "hi"
    return "hi-Latn" if is_romanised_hindi(text) else "en"
