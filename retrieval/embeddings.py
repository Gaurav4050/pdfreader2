"""
Gemini embeddings (gemini-embedding-2, 768-d).

gemini-embedding-2 has no task_type field; the retrieval task is given as a
text prefix, as documented by Google:
  query:    "task: search result | query: {text}"
  document: "title: {title} | text: {text}"   (title "none" when unknown)
The model re-normalises truncated vectors itself; vectors are L2-normalised
again here so cosine scores stay exact whatever model is configured.
"""
import numpy as np
from google.genai import types

import config
from utils.llm_client import client, with_retries


def _normalise(vectors) -> list[list[float]]:
    arr = np.asarray(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
    return arr.tolist()


def _call(texts: list[str]) -> list[list[float]]:
    response = with_retries(
        client().models.embed_content,
        model=config.EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=config.EMBEDDING_DIM),
    )
    return [e.values for e in response.embeddings]


def _embed(texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), config.EMBED_BATCH_SIZE):
        batch = texts[i:i + config.EMBED_BATCH_SIZE]
        vectors = _call(batch)
        if len(vectors) != len(batch):
            # a multimodal model may pool a multi-part request into one vector;
            # never let that misalign chunks and vectors
            vectors = [_call([t])[0] for t in batch]
        out.extend(vectors)
    return _normalise(out)


def _title(title: str | None) -> str:
    title = (title or "").strip().replace("|", " ")
    return title or "none"


def embed_documents(texts: list[str], title: str | None = None) -> list[list[float]]:
    prefix = config.EMBED_DOC_PREFIX.format(title=_title(title))
    return _embed([prefix + t for t in texts])


def embed_query(text: str) -> list[float]:
    return _embed([config.EMBED_QUERY_PREFIX + text])[0]
