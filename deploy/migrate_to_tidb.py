"""One-time copy of the local data to TiDB Cloud, run from the computer that has it.

Copies the local MySQL tables `articles` and `crawl_state`, and every passage with its
embedding from the local ChromaDB index (indexes/vector), so nothing is re-embedded.
Rerunning is safe: rows already in TiDB are skipped.

Before running:
  1. Create the tables in TiDB: sql/001, 003 (the ALTER part) and 004.
  2. Keep the local DB_* settings in .env (the source), and add the TiDB ones (the target):
       TIDB_HOST=gateway01....tidbcloud.com
       TIDB_PORT=4000
       TIDB_USER=xxxx.root
       TIDB_PASSWORD=...
       TIDB_NAME=sports_ir
Run from the project root with the project's virtual environment:
    python deploy/migrate_to_tidb.py [--skip-articles] [--skip-chunks]
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import pymysql  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from sportsfinder.config import ENV_PATH, INDEX_DIR  # noqa: E402
from sportsfinder.indexing import corpus  # noqa: E402
from sportsfinder.retrieval.tidb import vector_literal  # noqa: E402

BATCH = 500


def connect_tidb():
    import certifi

    load_dotenv(ENV_PATH, interpolate=False)
    missing = [k for k in ("TIDB_HOST", "TIDB_USER", "TIDB_PASSWORD", "TIDB_NAME") if not os.getenv(k)]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in .env (see the top of this file).")
    return pymysql.connect(
        host=os.environ["TIDB_HOST"], port=int(os.getenv("TIDB_PORT", "4000")),
        user=os.environ["TIDB_USER"], password=os.environ["TIDB_PASSWORD"], database=os.environ["TIDB_NAME"],
        charset="utf8mb4", init_command="SET SESSION time_zone = '+00:00'", ssl={"ca": certifi.where()},
    )


def copy_table(source, target, table: str, key: str = "id") -> int:
    """Copy rows the target does not have yet (by primary key), in key order."""
    with target.cursor() as cursor:
        cursor.execute(f"SELECT COLUMN_NAME FROM information_schema.COLUMNS "
                       f"WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s", (table,))
        target_columns = {row[0] for row in cursor.fetchall()}
    copied, after = 0, None
    while True:
        with source.cursor() as cursor:
            where = f" WHERE {key} > %s" if after is not None else ""
            cursor.execute(f"SELECT * FROM {table}{where} ORDER BY {key} LIMIT %s",
                           ([after] if after is not None else []) + [BATCH])
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
        if not rows:
            return copied
        keep = [i for i, c in enumerate(columns) if c in target_columns]
        names = ", ".join(f"`{columns[i]}`" for i in keep)
        marks = ", ".join(["%s"] * len(keep))
        with target.cursor() as cursor:
            cursor.executemany(f"INSERT IGNORE INTO {table} ({names}) VALUES ({marks})",
                               [tuple(row[i] for i in keep) for row in rows])
        target.commit()
        copied += len(rows)
        after = rows[-1][columns.index(key)]
        print(f"  {table}: {copied:,} rows", end="\r", flush=True)


def copy_chunks(target) -> int:
    import chromadb

    from sportsfinder.retrieval.vector import COLLECTION

    collection = chromadb.PersistentClient(path=str(INDEX_DIR / "vector" / "chroma")).get_collection(COLLECTION)
    total, offset = collection.count(), 0
    started = time.perf_counter()
    while offset < total:
        batch = collection.get(limit=BATCH, offset=offset, include=["embeddings", "documents", "metadatas"])
        rows = [(int(m["article_id"]), int(m["chunk"]), doc, vector_literal(vec))
                for m, doc, vec in zip(batch["metadatas"], batch["documents"], batch["embeddings"])]
        with target.cursor() as cursor:
            cursor.executemany("INSERT IGNORE INTO chunks (article_id, chunk_index, text, embedding) "
                               "VALUES (%s, %s, %s, %s)", rows)
        target.commit()
        offset += len(batch["ids"])
        rate = offset / max(time.perf_counter() - started, 1e-9)
        print(f"  chunks: {offset:,} of {total:,} ({rate:.0f}/s)", end="\r", flush=True)
        if not batch["ids"]:
            break
    return offset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skip-articles", action="store_true", help="Do not copy articles and crawl_state")
    parser.add_argument("--skip-chunks", action="store_true", help="Do not copy passages and embeddings")
    args = parser.parse_args()

    target = connect_tidb()
    try:
        if not args.skip_articles:
            source = corpus.connect()  # the local MySQL from DB_* in .env
            try:
                print(f"\narticles: {copy_table(source, target, 'articles'):,} copied")
                print(f"crawl_state: {copy_table(source, target, 'crawl_state', key='source'):,} copied")
            finally:
                source.close()
        if not args.skip_chunks:
            print(f"\nchunks: {copy_chunks(target):,} copied")
    finally:
        target.close()
    print("Done. Check in TiDB: SELECT COUNT(*) FROM articles; SELECT COUNT(*) FROM chunks;")


if __name__ == "__main__":
    main()
