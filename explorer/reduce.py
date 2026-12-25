"""Squash high-dimensional embeddings down to 2D for plotting.

- `pca`: linear, fast, deterministic, and can place NEW points on an existing map.
- `tsne`: non-linear, keeps local neighbourhoods, distances between far clusters
  mean little, and new points cannot be added without re-running.
- `umap`: like t-SNE but faster and keeps more global shape (needs umap-learn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

REDUCERS = ("pca", "tsne", "umap")


@dataclass
class Projection:
    coords: np.ndarray  # (n, 2)
    method: str
    info: dict = field(default_factory=dict)
    project: Callable[[np.ndarray], np.ndarray] | None = None  # maps new vectors to 2D


def pca(x: np.ndarray) -> Projection:
    """PCA by hand with SVD, so students can see there is no magic."""
    mean = x.mean(axis=0)
    centred = x - mean
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    components = vt[:2]
    variance = (s**2) / max(1e-12, (s**2).sum())
    coords = centred @ components.T
    return Projection(
        coords=coords,
        method="pca",
        info={"explained_variance": [round(float(v), 4) for v in variance[:2]]},
        project=lambda new: (new - mean) @ components.T,
    )


def tsne(x: np.ndarray, perplexity: float | None = None, seed: int = 0) -> Projection:
    from sklearn.manifold import TSNE

    n = x.shape[0]
    perplexity = perplexity or max(2.0, min(30.0, (n - 1) / 3))
    coords = TSNE(
        n_components=2, perplexity=perplexity, init="pca", metric="cosine", random_state=seed
    ).fit_transform(x)
    return Projection(coords=coords, method="tsne", info={"perplexity": perplexity})


def umap(x: np.ndarray, seed: int = 0) -> Projection:
    try:
        import umap as umap_lib
    except ImportError as e:
        raise RuntimeError("umap needs `pip install umap-learn`") from e
    reducer = umap_lib.UMAP(n_components=2, metric="cosine", random_state=seed)
    coords = reducer.fit_transform(x)
    return Projection(coords=coords, method="umap", project=reducer.transform)


def reduce(x: np.ndarray, method: str = "pca") -> Projection:
    if method == "pca":
        return pca(x)
    if method == "tsne":
        return tsne(x)
    if method == "umap":
        return umap(x)
    raise ValueError(f"method must be one of {REDUCERS}")
