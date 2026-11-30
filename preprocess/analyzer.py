"""
Text normalisation and the BM25 analyzer.

normalize(): NFC + IndicNLP Hindi normaliser + control-character cleanup.
tokenize():  IndicNLP trivial tokenizer (splits on danda and punctuation).
analyze():   tokens for BM25. Each token is handled by its own script, so
             code-mixed text gets Hindi and English processing token by token:
             - Devanagari: Hindi stop words removed, Ramanathan-Rao light stem
             - Latin:      lower-cased, English stop words removed, Snowball
                           (Porter2) stem. Romanised Hindi function words are
                           also removed.
             - Numbers kept as-is; punctuation dropped.
"""
import re
import unicodedata
from functools import lru_cache

import snowballstemmer
import stopwordsiso
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
from indicnlp.tokenize import indic_tokenize

from preprocess.hindi_stemmer import hindi_stem
from preprocess.language import DEVANAGARI, ROMAN_HINDI_WORDS

_hi_normalizer = IndicNormalizerFactory().get_normalizer("hi")
_en_stemmer = snowballstemmer.stemmer("english")

HINDI_STOPWORDS = frozenset(stopwordsiso.stopwords("hi"))
# Snowball English stop-word list (the list NLTK ships). stopwords-iso "en" is
# not used for English because it removes content words such as "information".
ENGLISH_STOPWORDS = frozenset("""
i me my myself we our ours ourselves you your yours yourself yourselves he him
his himself she her hers herself it its itself they them their theirs themselves
what which who whom this that these those am is are was were be been being have
has had having do does did doing a an the and but if or because as until while
of at by for with about against between into through during before after above
below to from up down in out on off over under again further then once here
there when where why how all any both each few more most other some such no nor
not only own same so than too very s t can will just don should now d ll m o re
ve y ain aren couldn didn doesn hadn hasn haven isn ma mightn mustn needn shan
shouldn wasn weren won wouldn
""".split())

_CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_SPACES = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")
_LATIN_WORD = re.compile(r"^[a-z]+$")
_NUMBER = re.compile(r"^\d+([.,]\d+)*$")


def normalize(text: str) -> str:
    """Normalise text but keep paragraph breaks (needed by the chunker)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("�", "").replace("[UNK]", "")
    text = _CONTROL.sub(" ", text)
    text = _hi_normalizer.normalize(text)
    text = _SPACES.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def tokenize(text: str) -> list[str]:
    return indic_tokenize.trivial_tokenize(text, lang="hi")


@lru_cache(maxsize=200_000)
def _analyze_token(token: str) -> str | None:
    if DEVANAGARI.search(token):
        if token in HINDI_STOPWORDS:
            return None
        return hindi_stem(token)
    low = token.lower()
    if _LATIN_WORD.match(low):
        if low in ENGLISH_STOPWORDS or low in ROMAN_HINDI_WORDS:
            return None
        return _en_stemmer.stemWord(low)
    if _NUMBER.match(token):
        return token
    return None


def analyze(text: str) -> list[str]:
    out = []
    for token in tokenize(normalize(text)):
        term = _analyze_token(token)
        if term:
            out.append(term)
    return out
