"""Load sentences from a CSV (with a `text` column) or a plain text file."""

from __future__ import annotations

import csv
from pathlib import Path


def load_sentences(path: str | Path) -> tuple[list[str], list[str] | None]:
    """Return (texts, labels). Labels come from a `topic` or `label` column if present."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        texts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        return [t for t in texts if t], None

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "text" not in rows[0]:
        raise ValueError(f"{path} needs a header row with a 'text' column")
    texts = [r["text"].strip() for r in rows if r["text"].strip()]
    label_col = next((c for c in ("topic", "label") if c in rows[0]), None)
    labels = [r[label_col].strip() for r in rows if r["text"].strip()] if label_col else None
    return texts, labels
