"""Near-duplicate detection for articles: exact fingerprints plus shingle Jaccard similarity.

Two articles are duplicates when their cleaned text is identical (same content_hash), or when
their cleaned titles match and their texts share at least NEAR_DUPLICATE_JACCARD of their
5-word shingles. Same title alone is not enough: e.g. two "Prediction: Wales vs Portugal"
previews for different matches.

Used by the crawler (crawler/storage.py) before every insert, and by the CLI:
    python -m sportsfinder.dedup backfill   # fill content_hash/title_key for existing rows
    python -m sportsfinder.dedup clean      # move duplicates to articles_removed_duplicates
"""

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from hashlib import sha256

SHINGLE_SIZE = 5
NEAR_DUPLICATE_JACCARD = 0.8
MIN_HASHED_CHARS = 200  # very short bodies (e.g. empty video pages) are not fingerprinted


def clean(text: str | None) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    ascii_text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def title_key(title: str | None) -> str:
    return clean(title)[:500]


def content_hash(content: str | None) -> str | None:
    body = clean(content)
    return sha256(body.encode()).hexdigest() if len(body) >= MIN_HASHED_CHARS else None


def shingles(text: str, size: int = SHINGLE_SIZE) -> set[str]:
    words = clean(text).split()
    return {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def is_near_duplicate(content: str, other: str, threshold: float = NEAR_DUPLICATE_JACCARD) -> bool:
    return jaccard(shingles(content), shingles(other)) >= threshold


def find_duplicates(rows: list[tuple[int, str, str]]) -> dict[int, int]:
    """rows = (id, title, content). Returns {duplicate id: id of the kept, oldest copy}."""
    remove: dict[int, int] = {}
    by_hash: dict[str, int] = {}
    by_title: dict[str, list[tuple[int, set[str]]]] = defaultdict(list)
    for article_id, title, content in sorted(rows):
        digest = content_hash(content)
        if digest and digest in by_hash:
            remove[article_id] = by_hash[digest]
            continue
        own = shingles(content)
        group = by_title[title_key(title)]
        match = next((kept for kept, other in group if jaccard(own, other) >= NEAR_DUPLICATE_JACCARD), None)
        if match is not None:
            remove[article_id] = match
            if digest:
                by_hash.setdefault(digest, match)  # later exact copies of this one map to the kept article
            continue
        if digest:
            by_hash[digest] = article_id
        group.append((article_id, own))
    return remove


def _connect():
    from sportsfinder.indexing.corpus import connect

    return connect()


def backfill(connection) -> int:
    with connection.cursor() as cursor:
        cursor.execute("SELECT id, title, content FROM articles WHERE title_key IS NULL")
        rows = cursor.fetchall()
        for article_id, title, content in rows:
            cursor.execute("UPDATE articles SET title_key = %s WHERE id = %s", (title_key(title), article_id))
    connection.commit()
    return len(rows)


def clean_duplicates(connection) -> dict[int, int]:
    """Move duplicates to articles_removed_duplicates, then set content_hash on the survivors."""
    with connection.cursor() as cursor:
        cursor.execute("SELECT id, title, content FROM articles")
        rows = cursor.fetchall()
        remove = find_duplicates(rows)
        if remove:
            ids = list(remove)
            marks = ",".join(["%s"] * len(ids))
            cursor.execute("CREATE TABLE IF NOT EXISTS articles_removed_duplicates LIKE articles")
            cursor.execute(f"INSERT IGNORE INTO articles_removed_duplicates SELECT * FROM articles WHERE id IN ({marks})", ids)
            cursor.execute(f"DELETE FROM articles WHERE id IN ({marks})", ids)
        for article_id, _, content in rows:
            if article_id not in remove:
                cursor.execute("UPDATE articles SET content_hash = %s WHERE id = %s AND content_hash IS NULL",
                               (content_hash(content), article_id))
    connection.commit()
    return remove


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["backfill", "clean"])
    parser.add_argument("--log", help="write {removed id: kept id} JSON here (clean only)")
    args = parser.parse_args()
    connection = _connect()
    if args.command == "backfill":
        print(f"title_key set on {backfill(connection)} articles")
    else:
        remove = clean_duplicates(connection)
        if args.log:
            with open(args.log, "w") as handle:
                json.dump({str(k): v for k, v in remove.items()}, handle)
        print(f"moved {len(remove)} duplicates to articles_removed_duplicates")


if __name__ == "__main__":
    main()
