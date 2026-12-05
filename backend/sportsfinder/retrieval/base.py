"""The interface every retrieval method implements."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Hit:
    article_id: int
    score: float
    rank: int


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[Hit]: ...


def top_k(article_ids: np.ndarray, scores: np.ndarray, k: int) -> list[Hit]:
    """Return the k best positive scores as ranked hits (ties broken by lower article id)."""
    positive = np.flatnonzero(scores > 0)
    if positive.size == 0:
        return []
    if positive.size > k:
        positive = positive[np.argpartition(-scores[positive], k - 1)[:k]]
    order = sorted(positive, key=lambda i: (-scores[i], article_ids[i]))
    return [Hit(int(article_ids[i]), float(scores[i]), rank) for rank, i in enumerate(order, 1)]


def write_manifest(directory: Path, method: str, article_ids: np.ndarray, **extra) -> dict:
    manifest = {
        "method": method,
        "count": int(article_ids.size),
        "max_article_id": int(article_ids.max()) if article_ids.size else 0,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_manifest(directory: Path) -> dict:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
