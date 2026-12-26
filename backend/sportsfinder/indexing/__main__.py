"""Build and inspect search indexes from the MySQL corpus.

    python -m sportsfinder.indexing inspect salah [--limit 10]
    python -m sportsfinder.indexing stats
    python -m sportsfinder.indexing build --method {tfidf,bm25,vector} [--max-id N] [--out DIR]
    python -m sportsfinder.indexing update    # add articles newer than the indexes
    python -m sportsfinder.indexing tidb-sync # hosted search: add new passages to TiDB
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
BUILDERS["vector"] = None  # streamed and resumable, see build_vector()


def build_vector(out: Path, max_id: int | None, limit: int | None = None) -> dict:
    """Embed article chunks into ChromaDB; rerunning continues where an interrupted build stopped."""
    from itertools import islice

    from sportsfinder.indexing.chunk import chunk_article
    from sportsfinder.retrieval.vector import SentenceTransformerEmbedder, VectorRetriever, timed

    retriever = VectorRetriever(out, SentenceTransformerEmbedder())
    start_after = retriever.manifest()["max_article_id"]
    if start_after:
        print(f"Resuming after article id {start_after}")
    connection = corpus.connect()
    try:
        articles = corpus.iter_articles(connection, min_id=start_after or None, max_id=max_id)
        items = (
            (a.id, chunk_article(a.id, a.title, a.content),
             {"source": a.source, "published_ts": int(a.published_at.timestamp()) if a.published_at else 0})
            for a in islice(articles, limit)
        )
        return retriever.add(items, progress=timed())
    finally:
        connection.close()


def build(method: str, out: Path, max_id: int | None, limit: int | None = None) -> dict:
    if method == "vector":
        return build_vector(out, max_id, limit)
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
    b.add_argument("--limit", type=int, help="vector only: embed at most N more articles (for a trial run)")
    i = sub.add_parser("inspect", help="Show df, idf and the posting list for a word (TF-IDF index)")
    i.add_argument("word")
    i.add_argument("--limit", type=int, default=10)
    sub.add_parser("stats", help="Show vocabulary and posting statistics (TF-IDF index)")
    sub.add_parser("update", help="Index articles added to MySQL since the last build")
    t = sub.add_parser("tidb-sync", help="Hosted search: embed new articles' passages into TiDB")
    t.add_argument("--batch", type=int, default=256, help="Passages embedded per batch")
    args = parser.parse_args()
    if args.command == "tidb-sync":
        from sportsfinder.indexing.tidb_sync import main as sync_main
        return sync_main(args.batch)
    if args.command == "update":
        from sportsfinder.indexing.update import main as update_main
        return update_main()

    if args.command == "inspect":
        return inspect_word(args.word, args.limit)
    if args.command == "stats":
        return print_stats()

    out = args.out or INDEX_DIR / args.method
    started = time.perf_counter()
    manifest = build(args.method, out, args.max_id, args.limit)
    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Built {args.method}: {manifest['count']} articles, max id {manifest['max_article_id']}, "
          f"{time.perf_counter() - started:.1f}s, {size_mb:.1f} MB at {out}")
    for key, value in manifest.items():
        if key not in {"method", "count", "max_article_id"}:
            print(f"  {key}: {value}")


def inspect_word(word: str, limit: int) -> None:
    from sportsfinder.indexing.inspect import term_info
    from sportsfinder.retrieval.tfidf import TfidfRetriever

    info = term_info(TfidfRetriever.load(INDEX_DIR / "tfidf"), word, limit)
    if info is None:
        print(f'"{word}" is not a single index term (stopword, too short, or several words).')
        return
    print(f'"{info.query}" -> term "{info.term}": df = {info.df}, idf = {info.idf:.4f}')
    if not info.postings:
        return
    connection = corpus.connect()
    try:
        articles = corpus.fetch_articles(connection, [p.article_id for p in info.postings])
    finally:
        connection.close()
    from sportsfinder.indexing.preprocess import DEFAULT_ANALYZER, document_text
    print(f"Top {len(info.postings)} postings by TF-IDF weight:")
    print("  article    tf  length  weight  title")
    for p in info.postings:
        a = articles.get(p.article_id)
        tf = DEFAULT_ANALYZER(document_text(a.title, a.content)).count(info.term) if a else 0
        print(f"  {p.article_id:>7} {tf:>5} {p.doc_length:>7}  {p.weight:.4f}  {(a.title if a else '?')[:70]}")


def print_stats() -> None:
    from sportsfinder.indexing.inspect import index_stats
    from sportsfinder.retrieval.tfidf import TfidfRetriever

    stats = index_stats(TfidfRetriever.load(INDEX_DIR / "tfidf"))
    for key, value in stats.items():
        if key != "most_common_terms":
            print(f"{key}: {value:,.1f}" if isinstance(value, float) else f"{key}: {value:,}")
    print("most common terms (df):", ", ".join(f"{t} ({d:,})" for t, d in stats["most_common_terms"]))


if __name__ == "__main__":
    main()
