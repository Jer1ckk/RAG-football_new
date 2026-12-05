"""Search an index from the command line.

    python -m sportsfinder.retrieval search --method tfidf "salah injury" [-k 10]
"""

import argparse
import time
from pathlib import Path

from sportsfinder.config import INDEX_DIR
from sportsfinder.indexing import corpus


def load(method: str, directory: Path):
    if method == "tfidf":
        from sportsfinder.retrieval.tfidf import TfidfRetriever
        return TfidfRetriever.load(directory)
    if method == "bm25":
        from sportsfinder.retrieval.bm25 import Bm25Retriever
        return Bm25Retriever.load(directory)
    raise ValueError(f"Unknown method {method}")


METHODS = ["tfidf", "bm25"]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m sportsfinder.retrieval")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("search", help="Run a query")
    s.add_argument("query")
    s.add_argument("--method", choices=METHODS, required=True)
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--index", type=Path, help="Index directory (default: indexes/<method>)")
    args = parser.parse_args()

    retriever = load(args.method, args.index or INDEX_DIR / args.method)
    started = time.perf_counter()
    hits = retriever.search(args.query, args.k)
    elapsed_ms = (time.perf_counter() - started) * 1000

    connection = corpus.connect()
    try:
        articles = corpus.fetch_articles(connection, [h.article_id for h in hits])
    finally:
        connection.close()
    print(f'{args.method} "{args.query}": {len(hits)} hits in {elapsed_ms:.0f} ms')
    for hit in hits:
        a = articles.get(hit.article_id)
        date = a.published_at.date() if a and a.published_at else "no date"
        title = a.title if a else "(missing from MySQL)"
        print(f"{hit.rank:>3}. {hit.score:.4f}  [{hit.article_id}] {date}  {title[:90]}")


if __name__ == "__main__":
    main()
