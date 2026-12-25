from fastapi.testclient import TestClient

import explorer.app as app_module
from explorer.cli import main, to_html


def client():
    app_module.app.state.explorer = None
    return TestClient(app_module.app)


def test_index_and_datasets():
    c = client()
    assert "Embeddings explorer" in c.get("/").text
    assert c.get("/api/datasets").json() == ["sentences.csv", "tricky.csv"]
    d = c.get("/api/datasets/sentences.csv").json()
    assert len(d["texts"]) == len(d["labels"]) == 72
    assert c.get("/api/datasets/..%2Fpyproject.toml").status_code == 404


def test_explore_then_neighbours():
    c = client()
    assert c.post("/api/neighbours", json={"query": "rain"}).status_code == 400
    d = c.get("/api/datasets/sentences.csv").json()
    r = c.post("/api/explore", json={**d, "backend": "tfidf", "reducer": "pca", "k": 6})
    assert r.status_code == 200 and r.json()["k"] == 6
    n = c.post("/api/neighbours", json={"query": "Heavy rain and thunderstorms", "n": 3}).json()
    assert len(n["neighbours"]) == 3 and n["xy"] is not None


def test_explore_validation():
    c = client()
    assert c.post("/api/explore", json={"texts": ["a", "b"]}).status_code == 422
    assert c.post("/api/explore", json={"texts": ["a b", "c d", "e f", "g h"], "reducer": "mds", "backend": "tfidf"}).status_code == 400


def test_cli_writes_html_and_json(tmp_path, capsys):
    out, js = tmp_path / "map.html", tmp_path / "r.json"
    assert main(["data/sentences.csv", "--backend", "tfidf", "--k", "6", "--out", str(out), "--json", str(js)]) == 0
    assert "backend=tfidf" in capsys.readouterr().out
    page = out.read_text()
    assert "cdn.plot.ly" in page and "Plotly.newPlot" in page and js.exists()


def test_html_escapes_script_breakout():
    page = to_html({"clusters": [], "points": [{"text": "</script><b>x"}], "backend": "b", "reducer": "r", "k": 1}, "t")
    assert "</script><b>" not in page
