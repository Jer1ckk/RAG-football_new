"""Shared helpers for the evaluation scripts (run from the project root)."""

import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

METHODS = ["tfidf", "bm25", "vector", "hybrid"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def snapshot_max_id() -> int:
    return json.loads((EVAL_DIR / "snapshot.json").read_text(encoding="utf-8"))["max_article_id"]


def load_retrievers(methods: list[str] = METHODS) -> dict:
    from sportsfinder.config import INDEX_DIR
    from sportsfinder.retrieval.__main__ import load

    limit = snapshot_max_id()
    retrievers = {}
    for method in methods:
        directory = INDEX_DIR / method
        if method != "hybrid":
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if manifest["max_article_id"] != limit:
                raise SystemExit(
                    f"{method} index covers up to id {manifest['max_article_id']}, snapshot is {limit}. "
                    f"Rebuild with: python -m sportsfinder.indexing build --method {method} --max-id {limit}"
                )
        retrievers[method] = load(method, directory)
    return retrievers
