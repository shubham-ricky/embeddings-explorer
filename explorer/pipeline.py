"""Glue: texts -> embeddings -> 2D map + clusters -> a JSON-friendly result."""

from __future__ import annotations

import numpy as np

from . import cluster as cl
from .embed import get_embedder
from .label import name_clusters
from .reduce import reduce


class Explorer:
    def __init__(self, backend: str = "auto", reducer: str = "pca", k: int = 0, embedder=None):
        """`embedder` lets you plug in your own object with fit_embed() and embed()."""
        self.backend = backend
        self._custom_embedder = embedder
        self.reducer = reducer
        self.k = k
        self.texts: list[str] = []
        self.vectors: np.ndarray | None = None
        self.embedder = None
        self.projection = None
        self.clustering = None

    def run(
        self,
        texts: list[str],
        labels: list[str] | None = None,
        name_with_claude: bool = False,
        client=None,
    ) -> dict:
        texts = [t.strip() for t in texts if t and t.strip()]
        if len(texts) < 4:
            raise ValueError("add at least 4 sentences")
        if labels is not None and len(labels) != len(texts):
            labels = None

        self.texts = texts
        self.embedder = self._custom_embedder or get_embedder(self.backend)
        self.vectors = self.embedder.fit_embed(texts)
        self.projection = reduce(self.vectors, self.reducer)
        # Cluster in the full embedding space, not on the 2D picture.
        self.clustering = cl.kmeans(self.vectors, self.k)

        terms = cl.top_terms(texts, self.clustering.labels)
        reps = cl.representatives(self.vectors, self.clustering, n=5)
        sizes = np.bincount(self.clustering.labels, minlength=self.clustering.k)
        clusters = [
            {
                "id": c,
                "size": int(sizes[c]),
                "top_terms": terms.get(c, []),
                "examples": [texts[i] for i in reps[c]],
                "name": " / ".join(terms.get(c, [])[:3]) or f"cluster {c}",
                "description": "",
            }
            for c in range(self.clustering.k)
        ]

        naming = "top words"
        naming_error = None
        if name_with_claude:
            try:
                names = name_clusters(clusters, client=client)
                for c in clusters:
                    if c["id"] in names:
                        c.update(names[c["id"]])
                naming = "claude"
            except Exception as e:  # LabelError, auth or network: keep the map anyway
                naming_error = str(e)

        coords = self.projection.coords
        points = [
            {
                "i": i,
                "text": t,
                "x": round(float(coords[i, 0]), 5),
                "y": round(float(coords[i, 1]), 5),
                "cluster": int(self.clustering.labels[i]),
                "label": labels[i] if labels else None,
            }
            for i, t in enumerate(texts)
        ]
        metrics = {"silhouette": self.clustering.silhouette, "k_tried": self.clustering.tried}
        if labels:
            metrics["adjusted_rand_index"] = cl.agreement(self.clustering.labels, labels)

        return {
            "backend": self.embedder.name,
            "backend_note": getattr(self.embedder, "fallback_reason", None),
            "reducer": self.projection.method,
            "reducer_info": self.projection.info,
            "dims": int(self.vectors.shape[1]),
            "k": self.clustering.k,
            "naming": naming,
            "naming_error": naming_error,
            "metrics": metrics,
            "clusters": clusters,
            "points": points,
        }

    def neighbours(self, query: str, n: int = 5) -> dict:
        """Nearest sentences by cosine similarity, plus where the query lands on the map."""
        if self.vectors is None:
            raise RuntimeError("run() first")
        q = self.embedder.embed([query])
        sims = (self.vectors @ q.T).ravel()
        order = np.argsort(-sims)[:n]
        result = {
            "query": query,
            "neighbours": [
                {"i": int(i), "text": self.texts[i], "similarity": round(float(sims[i]), 4)}
                for i in order
            ],
            "xy": None,
        }
        if self.projection.project is not None:
            xy = self.projection.project(q)[0]
            result["xy"] = [round(float(xy[0]), 5), round(float(xy[1]), 5)]
        return result
