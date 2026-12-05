"""Build search indexes from the MySQL corpus.

    python -m sportsfinder.indexing build --method {tfidf,bm25} [--max-id N] [--out DIR]
"""

import argparse
import time
from pathlib import Path

from sportsfinder.config import INDEX_DIR
from sportsfinder.indexing import corpus
from sportsfinder.indexing.preprocess import document_text

BUILDERS = {}


def _tfidf():
    from sportsfinder.retrieval.tfidf import TfidfRetriever
    return TfidfRetriever


def _bm25():
    from sportsfinder.retrieval.bm25 import Bm25Retriever
    return Bm25Retriever


BUILDERS["tfidf"] = _tfidf
BUILDERS["bm25"] = _bm25


def build(method: str, out: Path, max_id: int | None) -> dict:
    retriever_class = BUILDERS[method]()
    connection = corpus.connect()
    try:
        docs = ((a.id, document_text(a.title, a.content)) for a in corpus.iter_articles(connection, max_id=max_id))
        retriever = retriever_class.build(docs)
    finally:
        connection.close()
    return retriever.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sportsfinder.indexing")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Build an index from MySQL")
    b.add_argument("--method", choices=sorted(BUILDERS), required=True)
    b.add_argument("--max-id", type=int, help="Only index articles with id <= N (evaluation snapshot)")
    b.add_argument("--out", type=Path, help="Output directory (default: indexes/<method>)")
    args = parser.parse_args()

    out = args.out or INDEX_DIR / args.method
    started = time.perf_counter()
    manifest = build(args.method, out, args.max_id)
    size_mb = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"Built {args.method}: {manifest['count']} articles, max id {manifest['max_article_id']}, "
          f"{time.perf_counter() - started:.1f}s, {size_mb:.1f} MB at {out}")
    for key, value in manifest.items():
        if key not in {"method", "count", "max_article_id"}:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
