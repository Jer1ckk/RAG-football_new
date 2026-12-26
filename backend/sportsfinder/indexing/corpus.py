"""Read articles from MySQL, the source of truth for every index."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

import pymysql

from sportsfinder.config import database_settings, ssl_options


@dataclass(frozen=True)
class Article:
    id: int
    title: str
    content: str
    published_at: datetime | None
    source: str
    url: str


def connect() -> pymysql.connections.Connection:
    s = database_settings()
    return pymysql.connect(
        host=s.host, port=s.port, user=s.user, password=s.password, database=s.name,
        charset="utf8mb4", init_command="SET SESSION time_zone = '+00:00'", **ssl_options(),
    )


def _where(min_id: int | None, max_id: int | None) -> tuple[str, list[int]]:
    clauses, params = [], []
    if min_id is not None:
        clauses.append("id > %s")
        params.append(min_id)
    if max_id is not None:
        clauses.append("id <= %s")
        params.append(max_id)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), params


def iter_articles(
    connection, *, min_id: int | None = None, max_id: int | None = None, page_size: int = 1000
) -> Iterator[Article]:
    """Yield articles in id order, one page at a time; min_id is exclusive, max_id inclusive.

    Each page is a separate short query (keyset pagination on id), so slow consumers such as
    the embedding step never hold a long-running MySQL read open.
    """
    after = min_id
    while True:
        where, params = _where(after, max_id)
        sql = f"SELECT id, title, content, published_at, source, url FROM articles{where} ORDER BY id LIMIT %s"
        with connection.cursor() as cursor:
            cursor.execute(sql, [*params, page_size])
            rows = cursor.fetchall()
        for row in rows:
            yield Article(*row)
        if len(rows) < page_size:
            return
        after = rows[-1][0]


def count_articles(connection, *, min_id: int | None = None, max_id: int | None = None) -> int:
    where, params = _where(min_id, max_id)
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT COUNT(*) FROM articles{where}", params)
        return cursor.fetchone()[0]


def fetch_articles(connection, article_ids: list[int]) -> dict[int, Article]:
    """Look up articles by id, e.g. to show titles for search hits."""
    if not article_ids:
        return {}
    marks = ", ".join(["%s"] * len(article_ids))
    with connection.cursor() as cursor:
        cursor.execute(
            f"SELECT id, title, content, published_at, source, url FROM articles WHERE id IN ({marks})",
            list(article_ids),
        )
        return {row[0]: Article(*row) for row in cursor.fetchall()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the article corpus in MySQL.")
    parser.add_argument("--count", action="store_true", help="Print the number of articles")
    parser.add_argument("--head", type=int, metavar="N", help="Print the first N titles")
    args = parser.parse_args()
    connection = connect()
    try:
        if args.count or not args.head:
            print(count_articles(connection))
        if args.head:
            for i, article in enumerate(iter_articles(connection)):
                if i >= args.head:
                    break
                print(article.id, article.published_at, article.source, article.title[:80], sep=" | ")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
