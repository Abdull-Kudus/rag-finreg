"""Local sentence embeddings (bge-small, 384 dimensions) through fastembed / ONNX."""

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from finrag.config import settings

# bge models expect this instruction in front of search queries, not passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(settings.embed_model)


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    return np.array(list(_model().embed(texts, batch_size=batch_size)), dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return np.array(next(iter(_model().embed([QUERY_PREFIX + text]))), dtype=np.float32)
