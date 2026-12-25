# Embeddings explorer

A small web app that turns sentences into embeddings, plots them on a 2D map, and groups them into clusters you can click into. Built as a teaching project: every step (embed, reduce, cluster, label) is a short, readable Python module you can open in class.

```
sentences ──► embeddings (384-d) ──► PCA / t-SNE / UMAP ──► 2D map
                     │
                     └──► k-means ──► clusters ──► top words, typical members, optional Claude names
```

What you can do in the app:

- Paste your own sentences or load a sample set (72 sentences across 6 topics, plus a set of deliberately ambiguous ones).
- Switch between a neural embedding model and a TF-IDF baseline, and between PCA, t-SNE and UMAP.
- Let the app choose the number of clusters (best silhouette score) or set it yourself.
- Click a cluster to focus it and see all its members, colour points by cluster or by the known label.
- Type a new sentence to find its nearest neighbours by cosine similarity (with PCA, the query also appears on the map as a star).
- See silhouette score and, when labels exist, how well clusters agree with them (adjusted Rand index).
- Optionally ask Claude to name each cluster.

## Quick start

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m explorer.app          # open http://127.0.0.1:8000
```

The first run downloads the embedding model (BAAI/bge-small-en-v1.5, about 70 MB, via fastembed) and then runs fully offline on CPU. If the model can't be loaded, the app falls back to the TF-IDF baseline and says so on screen.

Prefer the command line?

```bash
python -m explorer.cli data/sentences.csv --reducer tsne --k 6 --out map.html
```

It prints a cluster summary and writes a standalone `map.html` you can open or share.

### Optional: name clusters with Claude

Tick "Name clusters with Claude" in the app, or pass `--name` on the command line. You need Claude API access:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

The call uses `claude-opus-5-6` with structured outputs (a JSON schema for the names) and low effort. Claude Opus 5.6 needs 30-day data retention; under zero data retention, change `MODEL` in `explorer/label.py` to `claude-opus-5-5`. If naming fails for any reason (no key, a refusal, or a reply that doesn't match the schema), the map still works and falls back to top-word names.

## Project layout

```
explorer/
  data.py       load a CSV (text, optional topic) or a .txt file
  embed.py      fastembed (neural) and TF-IDF + SVD (baseline) backends
  reduce.py     PCA written by hand with NumPy, t-SNE, UMAP
  cluster.py    k-means, automatic k, top words, typical members, agreement score
  label.py      optional Claude cluster naming with structured outputs
  pipeline.py   glues the steps together and returns JSON for the app
  app.py        FastAPI server
  cli.py        command line and standalone HTML export
  static/index.html   the whole front end (Plotly + plain JavaScript)
data/
  sentences.csv 72 sentences: sports, cooking, finance, space, programming, weather
  tricky.csv    6 sentences that sit between two topics
tests/          30 offline tests (no model download, no API key)
```

## Running the tests

```bash
pytest
```

The tests use the TF-IDF backend and a small fake "topic" embedder, so they need no download and no API key. One test sends a real request through the Anthropic SDK to a local stub server to check the request body.

## Classroom exercises

1. **Neural vs word overlap.** Build the map with `fastembed`, then with `tfidf`. Compare the agreement score (ARI). Why does TF-IDF fail to group "The striker scored twice" with "Our goalkeeper made a brilliant save"? What does the neural model know that TF-IDF does not?
2. **Reading a PCA map.** The metrics panel shows how much variance the two PCA axes keep. What does it mean if they keep only 15% of it? Are clusters that overlap on the map really mixed in the full embedding space? (Hint: clustering runs on the full vectors, not the 2D picture.)
3. **PCA vs t-SNE vs UMAP.** Switch reducers. Which one separates the topics most clearly? Can you trust the distance between two far-apart t-SNE clusters? Why can't the app place a new query on a t-SNE map?
4. **Choosing k.** Leave k on auto and look at the silhouette scores it tried (`k_tried` in the JSON, or the CLI with `--json`). Does the best silhouette match the true number of topics? Set k to 3 and to 10: which topics merge, and which split?
5. **Ambiguous sentences.** Add the six lines from `data/tricky.csv` to the end of the sample sentences. Where does "Shares in the rocket company soared after the successful launch" land? Use "Find similar sentences" to see which neighbours pull it each way.
6. **What does cosine similarity 0.6 mean?** Search for a sentence that is in the data, one that is a paraphrase, and one from a topic that isn't there at all. Compare the top similarity scores. Where would you set a threshold for "related"?
7. **Bring your own data.** Export anonymised short-answer responses or forum posts to a CSV with a `text` column. What themes appear? Do the top words and the typical members tell the same story?
8. **Claude as the labeller.** Compare top-word names with Claude's names. Read `explorer/label.py`: why does the code check `stop_reason` before parsing the JSON, and what should happen on `schema_enforcement_failed`?
9. **Swap the model.** In `embed.py`, list other models with `fastembed.TextEmbedding.list_supported_models()` and try a larger or multilingual one. Does the agreement score change? How much slower is it?
10. **Extend it.** Add DBSCAN or agglomerative clustering in `cluster.py` and a selector in the UI. Which method copes better with the ambiguous sentences?

## Notes and limits

- The app keeps one map in memory and is meant for one person at a time (a lecture demo or a student's laptop).
- Up to 2000 sentences per map. t-SNE gets slow above a few thousand.
- UMAP needs `pip install -e ".[umap]"`.
