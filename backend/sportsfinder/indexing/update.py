"""Bring the live indexes up to date with new MySQL articles (ids above each index's max id).

- vector: new chunks are embedded and added to ChromaDB (incremental, resumable).
- tfidf, bm25: rebuilt from scratch into "<name>.new", then swapped in with directory renames.
  A full rebuild is needed because idf and BM25's average length depend on every document;
  at ~50k articles it takes about 15 s each.

The API notices the changed manifests and reloads in the background (see api/app.py).
    python -m sportsfinder.indexing update
"""

import json
import shutil
import time
from pathlib import Path

from sportsfinder.config import INDEX_DIR
from sportsfinder.indexing import corpus

SPARSE = ("tfidf", "bm25")


def latest_article_id() -> int:
    connection = corpus.connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT COALESCE(MAX(id), 0) FROM articles")
            return int(cursor.fetchone()[0])
    finally:
        connection.close()


def indexed_max_id(directory: Path) -> int:
    path = directory / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))["max_article_id"] if path.exists() else 0


def swap_in(new: Path, live: Path) -> None:
    """Replace live with new. Readers that already loaded the old files are unaffected."""
    old = live.with_name(live.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if live.exists():
        live.rename(old)
    new.rename(live)
    shutil.rmtree(old, ignore_errors=True)


def update(index_dir: Path = INDEX_DIR, build=None, latest: int | None = None) -> dict:
    """Returns {method: number of new articles indexed}. `build` and `latest` are injectable for tests."""
    if build is None:
        from sportsfinder.indexing.__main__ import build
    latest = latest_article_id() if latest is None else latest
    report = {}

    vector_dir = index_dir / "vector"
    before = json.loads((vector_dir / "manifest.json").read_text())["count"] if (vector_dir / "manifest.json").exists() else 0
    if indexed_max_id(vector_dir) < latest:
        report["vector"] = build("vector", vector_dir, None)["count"] - before
    else:
        report["vector"] = 0

    for method in SPARSE:
        live = index_dir / method
        if indexed_max_id(live) >= latest:
            report[method] = 0
            continue
        new = index_dir / f"{method}.new"
        shutil.rmtree(new, ignore_errors=True)
        previous = json.loads((live / "manifest.json").read_text())["count"] if (live / "manifest.json").exists() else 0
        manifest = build(method, new, None)
        swap_in(new, live)
        report[method] = manifest["count"] - previous
    return report


def main() -> None:
    started = time.perf_counter()
    report = update()
    if not any(report.values()):
        print("Indexes are up to date.")
    else:
        print(", ".join(f"{m}: +{n} articles" for m, n in report.items()))
    print(f"Done in {time.perf_counter() - started:.1f}s")
