import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from explorer.data import load_sentences

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def sample():
    return load_sentences(DATA / "sentences.csv")


class TopicEmbedder:
    """Stands in for a good neural model: one direction per known topic, plus noise.

    Lets the tests check the whole pipeline offline, without downloading a model.
    """

    name = "fake-topic"

    def __init__(self, texts, labels, dims=16, seed=0):
        rng = np.random.default_rng(seed)
        topics = sorted(set(labels))
        self.axes = {t: rng.normal(size=dims) for t in topics}
        self.lookup = {txt: lab for txt, lab in zip(texts, labels)}
        self.rng = rng
        self.dims = dims

    def _vec(self, text):
        base = self.axes.get(self.lookup.get(text), np.zeros(self.dims))
        v = base + 0.15 * self.rng.normal(size=self.dims)
        return v / np.linalg.norm(v)

    def fit_embed(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed(self, texts):
        return self.fit_embed(texts)


@pytest.fixture
def topic_embedder(sample):
    texts, labels = sample
    return TopicEmbedder(texts, labels)


class FakeClient:
    """Mimics client.beta.messages.create and records the request."""

    def __init__(self, payload=None, stop_reason="end_turn", text=None):
        self.calls = []
        body = text if text is not None else json.dumps(payload)
        response = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=body)])

        def create(**kwargs):
            self.calls.append(kwargs)
            return response

        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))
