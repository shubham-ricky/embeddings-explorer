"""A small FastAPI app: paste sentences, see the map, click clusters, search neighbours.

Run:  python -m explorer.app   then open http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .data import load_sentences
from .pipeline import Explorer

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
MAX_SENTENCES = 2000

app = FastAPI(title="Embeddings explorer")
app.state.explorer = None  # one shared map: this is a single-user classroom tool


class ExploreRequest(BaseModel):
    texts: list[str] = Field(..., min_length=4, max_length=MAX_SENTENCES)
    labels: list[str] | None = None
    backend: str = "auto"
    reducer: str = "pca"
    k: int = Field(0, ge=0, le=30, description="0 = choose k automatically")
    name_with_claude: bool = False


class NeighbourRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    n: int = Field(5, ge=1, le=50)


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/datasets")
def datasets():
    return sorted(p.name for p in DATA.glob("*.csv"))


@app.get("/api/datasets/{name}")
def dataset(name: str):
    path = DATA / name
    if path.parent != DATA or not path.is_file():
        raise HTTPException(404, "no such dataset")
    texts, labels = load_sentences(path)
    return {"texts": texts, "labels": labels}


@app.post("/api/explore")
def explore(req: ExploreRequest):
    explorer = Explorer(backend=req.backend, reducer=req.reducer, k=req.k)
    try:
        result = explorer.run(req.texts, req.labels, name_with_claude=req.name_with_claude)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e)) from e
    app.state.explorer = explorer
    return result


@app.post("/api/neighbours")
def neighbours(req: NeighbourRequest):
    if app.state.explorer is None:
        raise HTTPException(400, "build a map first")
    return app.state.explorer.neighbours(req.query, req.n)


def main():
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the embeddings explorer web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
