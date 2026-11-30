"""
Sentence-aware recursive chunker.

Text is split recursively: paragraphs -> sentences (danda, ., ?, !) ->
token windows (only for sentences longer than a chunk). Sentences are then
packed into chunks of about CHUNK_TOKENS IndicNLP tokens, and each new chunk
starts with the trailing sentences of the previous one, up to
CHUNK_OVERLAP x CHUNK_TOKENS tokens.
"""
import re

import config
from preprocess.analyzer import tokenize

_SENTENCE_END = re.compile(r"(?<=[.!?।॥])\s+")


def _split_long(sentence: str, size: int, overlap: int) -> list[str]:
    tokens = sentence.split()
    step = max(1, size - overlap)
    return [" ".join(tokens[i:i + size]) for i in range(0, len(tokens), step)
            if tokens[i:i + size]]


def _units(text: str, size: int, overlap: int) -> list[tuple[str, int]]:
    """(sentence, token_count) pairs, with over-long sentences split."""
    units = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.replace("\n", " ").strip()
        for sentence in _SENTENCE_END.split(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            n = len(tokenize(sentence))
            if n > size:
                for piece in _split_long(sentence, size, overlap):
                    units.append((piece, len(tokenize(piece))))
            else:
                units.append((sentence, n))
    return units


def chunk_text(text: str, size: int = config.CHUNK_TOKENS,
               overlap_ratio: float = config.CHUNK_OVERLAP) -> list[str]:
    overlap = int(size * overlap_ratio)
    units = _units(text, size, overlap)
    chunks, current, current_len = [], [], 0
    carried_count, carried_len = 0, 0   # overlap units at the head of `current`

    for sentence, n in units:
        if current_len + n > size and len(current) > carried_count:
            chunks.append(" ".join(s for s, _ in current))
            # carry trailing sentences forward as overlap
            carried, carried_len = [], 0
            for s, k in reversed(current):
                if carried_len + k > overlap:
                    break
                carried.insert(0, (s, k))
                carried_len += k
            current, current_len, carried_count = carried, carried_len, len(carried)
        current.append((sentence, n))
        current_len += n

    new_units = current[carried_count:]
    if new_units:
        new_len = current_len - carried_len
        if chunks and new_len < config.MIN_CHUNK_TOKENS:
            # too short to stand alone: append only the new text to the last chunk
            chunks[-1] += " " + " ".join(s for s, _ in new_units)
        else:
            chunks.append(" ".join(s for s, _ in current))
    return chunks
