import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from explorer.label import MODEL, LabelError, build_prompt, name_clusters
from explorer.pipeline import Explorer

from conftest import FakeClient

CLUSTERS = [
    {"id": 0, "size": 3, "top_terms": ["rain", "storm"], "examples": ["Heavy rain tonight."]},
    {"id": 1, "size": 2, "top_terms": ["salt", "bake"], "examples": ["Bake the bread."]},
]
NAMES = {"clusters": [
    {"id": 0, "name": "Weather", "description": "Forecasts and storms."},
    {"id": 1, "name": "Cooking", "description": "Recipes and kitchen steps."},
]}


def test_pipeline_end_to_end(topic_embedder, sample):
    texts, labels = sample
    result = Explorer(k=6, embedder=topic_embedder).run(texts, labels)
    assert result["backend"] == "fake-topic" and result["k"] == 6
    assert len(result["points"]) == 72 and sum(c["size"] for c in result["clusters"]) == 72
    assert result["metrics"]["adjusted_rand_index"] > 0.95
    assert result["naming"] == "top words" and result["naming_error"] is None
    json.dumps(result)  # must be JSON-serialisable for the web app


def test_neighbours_and_query_position(topic_embedder, sample):
    texts, labels = sample
    ex = Explorer(k=6, embedder=topic_embedder)
    ex.run(texts, labels)
    r = ex.neighbours(texts[0], n=3)
    # The fake model adds fresh noise per call, so expect same-topic neighbours, not an exact match.
    assert all(labels[n["i"]] == "sports" for n in r["neighbours"])
    assert r["xy"] is not None and len(r["xy"]) == 2  # PCA can place new points


def test_pipeline_rejects_tiny_input():
    with pytest.raises(ValueError):
        Explorer(backend="tfidf").run(["a", "b"])


def test_tfidf_baseline_runs_offline(sample):
    texts, labels = sample
    result = Explorer(backend="tfidf", k=6).run(texts, labels)
    assert result["backend"] == "tfidf" and result["k"] == 6


def test_name_clusters_request_and_parse():
    client = FakeClient(NAMES)
    names = name_clusters(CLUSTERS, client=client)
    assert names[0]["name"] == "Weather" and names[1]["name"] == "Cooking"
    call = client.calls[0]
    assert call["model"] == MODEL == "claude-opus-5-6"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert "Heavy rain tonight." in call["messages"][0]["content"]


@pytest.mark.parametrize("stop", ["schema_enforcement_failed", "max_tokens", "refusal"])
def test_name_clusters_rejects_unusable_replies(stop):
    with pytest.raises(LabelError):
        name_clusters(CLUSTERS, client=FakeClient(NAMES, stop_reason=stop))


def test_name_clusters_bad_json():
    with pytest.raises(LabelError):
        name_clusters(CLUSTERS, client=FakeClient(text="not json"))


def test_pipeline_keeps_map_when_naming_fails(topic_embedder, sample):
    texts, labels = sample
    result = Explorer(k=6, embedder=topic_embedder).run(
        texts, labels, name_with_claude=True, client=FakeClient(NAMES, stop_reason="schema_enforcement_failed")
    )
    assert result["naming"] == "top words" and "schema_enforcement_failed" in result["naming_error"]


def test_pipeline_uses_claude_names(topic_embedder, sample):
    texts, labels = sample
    payload = {"clusters": [{"id": i, "name": f"Topic {i}", "description": "d"} for i in range(6)]}
    result = Explorer(k=6, embedder=topic_embedder).run(texts, labels, name_with_claude=True, client=FakeClient(payload))
    assert result["naming"] == "claude"
    assert [c["name"] for c in result["clusters"]] == [f"Topic {i}" for i in range(6)]


def test_prompt_wraps_sentences_as_data():
    prompt = build_prompt(CLUSTERS)
    assert '<cluster id="0" size="3">' in prompt and "top words: rain, storm" in prompt


def test_real_sdk_request_body(monkeypatch):
    """Send a request through the real anthropic SDK to a local stub and check the JSON body."""
    import anthropic

    seen = {}
    reply = {
        "id": "msg_test", "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "text", "text": json.dumps(NAMES)}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["beta"] = self.headers.get("anthropic-beta")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    try:
        client = anthropic.Anthropic(api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0)
        names = name_clusters(CLUSTERS, client=client)
    finally:
        server.shutdown()

    assert names[1]["name"] == "Cooking"
    assert seen["path"].startswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    body = seen["body"]
    assert body["model"] == "claude-opus-5-6" and body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["schema"]["required"] == ["clusters"]
