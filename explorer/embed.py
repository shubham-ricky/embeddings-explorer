"""Embedding backends.

- `fastembed`: a real sentence-embedding model (BAAI/bge-small-en-v1.5, 384 dims,
  runs locally on CPU, downloads ~70 MB the first time).
- `tfidf`: TF-IDF over character 3-5 grams, squeezed to a few dense dimensions
  with SVD (classic "latent semantic analysis"). No download, fully offline. It
  only sees shared spelling, so "striker" and "goalkeeper" look unrelated: a
  useful baseline to compare against the neural model in class.

Every backend returns L2-normalised vectors, so a dot product is cosine similarity.
"""

from __future__ import annotations

import numpy as np


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, dims: int = 10):
        self.dims = dims
        self._vectorizer = None
        self._svd = None
        self.fallback_reason = None

    def fit_embed(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        counts = self._vectorizer.fit_transform(texts)
        n_components = max(2, min(self.dims, counts.shape[0] - 1, counts.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=n_components, random_state=0)
        return _normalise(self._svd.fit_transform(counts))

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("call fit_embed() on a corpus first")
        return _normalise(self._svd.transform(self._vectorizer.transform(texts)))


class FastEmbedEmbedder:
    name = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # optional dependency

        self.model_name = model
        self._model = TextEmbedding(model_name=model)

    def fit_embed(self, texts: list[str]) -> np.ndarray:
        return self.embed(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(texts)), dtype=np.float32))


BACKENDS = ("auto", "fastembed", "tfidf")
_fastembed_cache: FastEmbedEmbedder | None = None  # loading the model takes a few seconds


def get_embedder(backend: str = "auto"):
    """`auto` uses fastembed when it is installed and falls back to tfidf."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if backend in ("auto", "fastembed"):
        global _fastembed_cache
        try:
            if _fastembed_cache is None:
                _fastembed_cache = FastEmbedEmbedder()
            return _fastembed_cache
        except Exception as e:
            if backend == "fastembed":
                raise
            fallback = TfidfEmbedder()
            fallback.fallback_reason = f"fastembed unavailable ({type(e).__name__}), using tfidf"
            return fallback
    return TfidfEmbedder()
