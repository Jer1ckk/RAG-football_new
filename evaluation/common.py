"""Shared helpers for the evaluation scripts (run from the project root)."""

import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = EVAL_DIR / "data"  # queries, grades and test questions
RESULTS_DIR = EVAL_DIR / "results"  # one folder per experiment: search, grading, reranker, models
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

METHODS = ["tfidf", "bm25", "vector", "hybrid"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def snapshot_max_id() -> int:
    return json.loads((DATA_DIR / "snapshot.json").read_text(encoding="utf-8"))["max_article_id"]


class SnapshotFilter:
    """Drops hits newer than the evaluation snapshot, so a growing live index stays comparable."""

    def __init__(self, inner, max_id: int):
        self.inner, self.max_id, self.name = inner, max_id, getattr(inner, "name", "filtered")

    def search(self, query: str, k: int = 10):
        from sportsfinder.retrieval.base import Hit

        depth = k
        while True:
            hits = self.inner.search(query, depth * 2)
            kept = [h for h in hits if h.article_id <= self.max_id]
            if len(kept) >= k or len(hits) < depth * 2:
                return [Hit(h.article_id, h.score, rank) for rank, h in enumerate(kept[:k], 1)]
            depth *= 2


def snapshot_sparse(method: str, limit: int):
    """TF-IDF/BM25 built over the snapshot only (idf must not see newer articles), cached in indexes/eval/."""
    from sportsfinder.config import INDEX_DIR
    from sportsfinder.indexing.__main__ import build
    from sportsfinder.retrieval.__main__ import load

    directory = INDEX_DIR / "eval" / f"{method}-snapshot"
    manifest = directory / "manifest.json"
    if not manifest.exists() or json.loads(manifest.read_text())["max_article_id"] != limit:
        print(f"Building {method} over the snapshot (ids <= {limit}) ...")
        build(method, directory, limit)
    return load(method, directory)


def load_retrievers(methods: list[str] = METHODS) -> dict:
    """The four methods restricted to the frozen snapshot, whatever the live indexes hold now."""
    from sportsfinder.config import INDEX_DIR
    from sportsfinder.retrieval.__main__ import load
    from sportsfinder.retrieval.hybrid import HybridRetriever

    limit = snapshot_max_id()
    base = {m: snapshot_sparse(m, limit) for m in ("tfidf", "bm25")}
    base["vector"] = SnapshotFilter(load("vector", INDEX_DIR / "vector"), limit)
    base["hybrid"] = HybridRetriever([base["bm25"], base["vector"]])
    return {m: base[m] for m in methods}