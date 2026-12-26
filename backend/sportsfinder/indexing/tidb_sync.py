"""Add passages for new articles to TiDB's `chunks` table (hosted search, SEARCH_BACKEND=tidb).

Articles with an id above the highest one already in `chunks` are split with chunk_article(),
embedded with the same bge-small model as the local vector index, and inserted. Rerunning is
safe: existing (article_id, chunk_index) rows are skipped.

    python -m sportsfinder.indexing tidb-sync [--batch 256]
"""

import time
from collections.abc import Iterable

from sportsfinder.indexing import corpus
from sportsfinder.indexing.chunk import Chunk, chunk_article
from sportsfinder.retrieval.tidb import vector_literal

INSERT = ("INSERT IGNORE INTO chunks (article_id, chunk_index, text, embedding) "
          "VALUES (%s, %s, %s, %s)")


def max_chunked_id(connection) -> int:
    with connection.cursor() as cursor:
        cursor.execute("SELECT COALESCE(MAX(article_id), 0) FROM chunks")
        return int(cursor.fetchone()[0])


def insert_chunks(connection, chunks: list[Chunk], vectors) -> None:
    rows = [(c.article_id, c.index, c.text, vector_literal(v)) for c, v in zip(chunks, vectors)]
    with connection.cursor() as cursor:
        cursor.executemany(INSERT, rows)
    connection.commit()


def sync(connection, embedder, batch: int = 256, articles: Iterable | None = None) -> int:
    """Embed and insert passages of articles newer than the newest in `chunks`; returns articles added."""
    if articles is None:
        articles = corpus.iter_articles(connection, min_id=max_chunked_id(connection) or None)
    pending: list[Chunk] = []
    added = 0

    def flush() -> None:
        if pending:
            insert_chunks(connection, pending, embedder.embed_documents([c.text for c in pending]))
            pending.clear()

    for article in articles:
        pending.extend(chunk_article(article.id, article.title, article.content))
        added += 1
        if len(pending) >= batch:
            flush()
    flush()
    return added


def main(batch: int = 256) -> None:
    from sportsfinder.retrieval.vector import SentenceTransformerEmbedder

    started = time.perf_counter()
    connection = corpus.connect()
    try:
        added = sync(connection, SentenceTransformerEmbedder(), batch)
    finally:
        connection.close()
    print(f"tidb-sync: {added} new articles split into passages and embedded in {time.perf_counter() - started:.0f} s")
