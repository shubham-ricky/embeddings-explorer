"""K-means clustering plus the tools to inspect what each cluster means."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Clustering:
    labels: np.ndarray  # cluster id per point
    k: int
    centroids: np.ndarray
    silhouette: float | None
    tried: dict[int, float]  # k -> silhouette, when k was chosen automatically


def kmeans(x: np.ndarray, k: int = 0, k_range: tuple[int, int] = (2, 10), seed: int = 0) -> Clustering:
    """Cluster with k-means. With k=0, pick the k with the best silhouette score."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = x.shape[0]

    def fit(kk: int):
        model = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(x)
        score = float(silhouette_score(x, model.labels_, metric="cosine")) if 1 < kk < n else None
        return model, score

    tried: dict[int, float] = {}
    if k <= 0:
        best = None
        for kk in range(k_range[0], min(k_range[1], n - 1) + 1):
            model, score = fit(kk)
            tried[kk] = round(score, 4)
            if best is None or score > best[1]:
                best = (model, score)
        model, score = best
    else:
        if k >= n:
            raise ValueError(f"k={k} must be smaller than the number of sentences ({n})")
        model, score = fit(k)

    return Clustering(
        labels=model.labels_.astype(int),
        k=int(model.n_clusters),
        centroids=model.cluster_centers_,
        silhouette=None if score is None else round(score, 4),
        tried=tried,
    )


def top_terms(texts: list[str], labels: np.ndarray, n_terms: int = 5) -> dict[int, list[str]]:
    """Words that are common in a cluster but rare elsewhere (class-based TF-IDF)."""
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(stop_words="english")
    counts = vectorizer.fit_transform(texts).toarray().astype(float)
    vocab = np.array(vectorizer.get_feature_names_out())
    clusters = sorted(set(labels.tolist()))
    per_cluster = np.vstack([counts[labels == c].sum(axis=0) for c in clusters])
    tf = per_cluster / np.clip(per_cluster.sum(axis=1, keepdims=True), 1, None)
    idf = np.log(1 + len(clusters) / np.clip((per_cluster > 0).sum(axis=0), 1, None))
    scores = tf * idf
    return {c: vocab[np.argsort(-scores[i])[:n_terms]].tolist() for i, c in enumerate(clusters)}


def representatives(x: np.ndarray, clustering: Clustering, n: int = 3) -> dict[int, list[int]]:
    """Indices of the points closest to each centroid: the most 'typical' members."""
    out = {}
    for c in range(clustering.k):
        idx = np.where(clustering.labels == c)[0]
        dists = np.linalg.norm(x[idx] - clustering.centroids[c], axis=1)
        out[c] = idx[np.argsort(dists)[:n]].tolist()
    return out


def agreement(labels: np.ndarray, truth: list[str]) -> float:
    """Adjusted Rand index between clusters and known labels (1 = perfect, ~0 = random)."""
    from sklearn.metrics import adjusted_rand_score

    return round(float(adjusted_rand_score(truth, labels)), 4)
