import numpy as np
import pytest

from explorer import cluster as cl
from explorer.data import load_sentences
from explorer.embed import TfidfEmbedder, get_embedder
from explorer.reduce import pca, reduce


def test_load_csv_and_txt(tmp_path, sample):
    texts, labels = sample
    assert len(texts) == len(labels) == 72
    assert set(labels) == {"sports", "cooking", "finance", "space", "programming", "weather"}
    p = tmp_path / "s.txt"
    p.write_text("one\n\ntwo\n  three  \n")
    assert load_sentences(p) == (["one", "two", "three"], None)


def test_csv_needs_text_column(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("sentence\nhello\n")
    with pytest.raises(ValueError, match="text"):
        load_sentences(p)


def test_tfidf_vectors_are_unit_length_and_queries_work(sample):
    texts, _ = sample
    emb = TfidfEmbedder()
    x = emb.fit_embed(texts)
    assert x.shape == (72, 10)
    assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6)
    # A sentence from the corpus is its own nearest neighbour.
    q = emb.embed([texts[5]])
    assert int(np.argmax(x @ q.T)) == 5


def test_tfidf_must_be_fitted_first():
    with pytest.raises(RuntimeError):
        TfidfEmbedder().embed(["hi"])


def test_get_embedder_tfidf_and_unknown():
    assert get_embedder("tfidf").name == "tfidf"
    with pytest.raises(ValueError):
        get_embedder("word2vec")


def test_pca_by_hand_matches_projection():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 8)) * np.array([5, 3, 1, 1, 1, 1, 1, 1])
    proj = pca(x)
    assert proj.coords.shape == (30, 2)
    ev = proj.info["explained_variance"]
    assert ev[0] >= ev[1] and sum(ev) <= 1
    # Projecting the same points again lands them exactly where they are on the map.
    assert np.allclose(proj.project(x), proj.coords)


def test_tsne_shape_and_no_projector(topic_embedder, sample):
    x = topic_embedder.fit_embed(sample[0])
    proj = reduce(x, "tsne")
    assert proj.coords.shape == (72, 2) and proj.project is None


def test_unknown_reducer():
    with pytest.raises(ValueError):
        reduce(np.zeros((5, 3)), "mds")


def test_kmeans_recovers_clean_topics(topic_embedder, sample):
    texts, labels = sample
    x = topic_embedder.fit_embed(texts)
    c = cl.kmeans(x, k=6)
    assert c.k == 6 and cl.agreement(c.labels, labels) > 0.95


def test_auto_k_picks_six_topics(topic_embedder, sample):
    x = topic_embedder.fit_embed(sample[0])
    c = cl.kmeans(x, k=0)
    assert c.k == 6
    assert max(c.tried, key=c.tried.get) == 6


def test_k_too_large():
    with pytest.raises(ValueError):
        cl.kmeans(np.eye(4), k=4)


def test_top_terms_and_representatives(topic_embedder, sample):
    texts, labels = sample
    x = topic_embedder.fit_embed(texts)
    c = cl.kmeans(x, k=6)
    terms = cl.top_terms(texts, c.labels)
    reps = cl.representatives(x, c, n=3)
    all_terms = {t for ts in terms.values() for t in ts}
    assert {"rain", "salt"} & all_terms
    for cid, idx in reps.items():
        assert len(idx) == 3 and all(c.labels[i] == cid for i in idx)
