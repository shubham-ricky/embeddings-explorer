"""Command line: build a map from a file, print a cluster summary, optionally save HTML.

    python -m explorer.cli data/sentences.csv --reducer tsne --k 6 --out map.html
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from .data import load_sentences
from .embed import BACKENDS
from .pipeline import Explorer
from .reduce import REDUCERS

PLOTLY = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def to_html(result: dict, title: str) -> str:
    """A single self-contained page with the plot and cluster list (no server needed)."""
    data = json.dumps(result).replace("</", "<\\/")  # safe inside <script>
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<script src="{PLOTLY}"></script>
<style>body{{font:14px system-ui,sans-serif;margin:16px}} #plot{{height:70vh}} li{{margin:2px 0}}</style>
</head><body>
<h2>{html.escape(title)}</h2><div id="plot"></div><div id="clusters"></div>
<script>
const R = {data};
const P = ["#2f6fde","#e8710a","#1e9e5a","#d93a52","#8b5cf6","#0ea5b7","#b8860b","#e05fae","#6b7280","#65a30d"];
const esc = s => s.replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
Plotly.newPlot("plot", R.clusters.map(c => {{
  const pts = R.points.filter(p => p.cluster === c.id);
  return {{type:"scatter", mode:"markers", name:c.id + ": " + c.name, x:pts.map(p=>p.x), y:pts.map(p=>p.y),
    text:pts.map(p=>esc(p.text)), hovertemplate:"%{{text}}<extra></extra>", marker:{{size:10, color:P[c.id % P.length]}}}};
}}), {{title: R.backend + " · " + R.reducer + " · k=" + R.k}});
document.getElementById("clusters").innerHTML = R.clusters.map(c =>
  "<h3>" + c.id + ": " + esc(c.name) + " (" + c.size + ")</h3><ul>" +
  R.points.filter(p => p.cluster === c.id).map(p => "<li>" + esc(p.text) + "</li>").join("") + "</ul>").join("");
</script></body></html>
"""


def summary(result: dict) -> str:
    m = result["metrics"]
    lines = [
        f"backend={result['backend']} ({result['dims']} dims)  reducer={result['reducer']}  k={result['k']}",
        f"silhouette={m['silhouette']}" + (
            f"  agreement with labels (ARI)={m['adjusted_rand_index']}" if "adjusted_rand_index" in m else ""
        ),
    ]
    if result.get("backend_note"):
        lines.append(f"note: {result['backend_note']}")
    if result.get("naming_error"):
        lines.append(f"note: Claude naming skipped: {result['naming_error']}")
    for c in result["clusters"]:
        lines.append(f"\n[{c['id']}] {c['name']}  ({c['size']} sentences)  top words: {', '.join(c['top_terms'])}")
        if c["description"]:
            lines.append(f"    {c['description']}")
        for t in c["examples"][:3]:
            lines.append(f"    - {t}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="CSV with a 'text' column (optional 'topic'), or a .txt file")
    parser.add_argument("--backend", choices=BACKENDS, default="auto")
    parser.add_argument("--reducer", choices=REDUCERS, default="pca")
    parser.add_argument("--k", type=int, default=0, help="number of clusters (0 = choose automatically)")
    parser.add_argument("--name", action="store_true", help="name clusters with Claude")
    parser.add_argument("--out", help="write a standalone HTML map here")
    parser.add_argument("--json", help="write the full result as JSON here")
    args = parser.parse_args(argv)

    texts, labels = load_sentences(args.path)
    result = Explorer(args.backend, args.reducer, args.k).run(texts, labels, name_with_claude=args.name)
    print(summary(result))
    if args.out:
        Path(args.out).write_text(to_html(result, f"Embeddings map: {Path(args.path).name}"), encoding="utf-8")
        print(f"\nwrote {args.out}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
