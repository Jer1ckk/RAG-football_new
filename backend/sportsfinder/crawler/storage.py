"""MySQL article storage and source-level crawl state."""

import os
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pymysql
from dotenv import load_dotenv

from sportsfinder.config import ssl_options
from sportsfinder.dedup import content_hash, is_near_duplicate, title_key


ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


def publication_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is not None:
        try:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        except OverflowError:
            return None
    return value.replace(microsecond=0) if value.year >= 1000 else None


class ArticleStorage:
    def __init__(self, source: str, *, checkpoint_source: str | None = None) -> None:
        self.source = source
        self.duplicates_skipped = 0
        self.checkpoint_source = checkpoint_source or source
        load_dotenv(ENV_PATH, interpolate=False)
        required = ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER")
        missing = [key for key in required if not os.getenv(key, "").strip()]
        if "DB_PASSWORD" not in os.environ:
            missing.append("DB_PASSWORD")
        if missing:
            raise ValueError(f"Set {', '.join(missing)} in .env or the environment (see .env.example).")
        try:
            port = int(os.environ["DB_PORT"])
            if not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            raise ValueError("DB_PORT must be an integer from 1 to 65535.") from None

        database = os.environ["DB_NAME"]
        try:
            self.connection = pymysql.connect(
                host=os.environ["DB_HOST"],
                port=port,
                user=os.environ["DB_USER"],
                password=os.environ["DB_PASSWORD"],
                database=database,
                charset="utf8mb4",
                autocommit=True,
                connect_timeout=5,
                read_timeout=10,
                write_timeout=10,
                init_command="SET SESSION time_zone = '+00:00'",
                **ssl_options(),
            )
        except pymysql.MySQLError as error:
            raise RuntimeError(
                f"MySQL connection failed (error {error.args[0]}). "
                "Check the server and DB_HOST, DB_PORT, DB_NAME, DB_USER and DB_PASSWORD in .env."
            ) from None

        try:
            # The connection owns the lock until close, including after an interrupted crawl.
            lock = sha256(f"sportsfinder:{database}:{source}".encode()).hexdigest()
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT GET_LOCK(%s, 0)", (lock,))
                if cursor.fetchone() != (1,):
                    raise RuntimeError(f"Another crawl is running for {source}.")
                cursor.execute("SELECT normalized_url, title_key, content_hash FROM articles LIMIT 0")
                cursor.execute(
                    """INSERT INTO crawl_state (source, status) VALUES (%s, 'running')
                       ON DUPLICATE KEY UPDATE status = 'running'""",
                    (self.checkpoint_source,),
                )
                cursor.execute(
                    "SELECT latest_published_at FROM crawl_state WHERE source = %s",
                    (self.checkpoint_source,),
                )
                self.checkpoint = cursor.fetchone()[0]
        except pymysql.MySQLError as error:
            self.close()
            raise RuntimeError(
                f"Could not initialize MySQL storage (error {error.args[0]}). "
                "Check the database grants and apply sql/001_mysql_storage.sql and sql/003_article_dedup.sql."
            ) from None
        except Exception:
            self.close()
            raise

    def find(self, normalized_url: str) -> tuple[str, datetime | None] | None:
        with self.connection.cursor() as cursor:
            cursor.execute(
                "SELECT source, published_at FROM articles WHERE normalized_url = %s", (normalized_url,)
            )
            return cursor.fetchone()

    def is_duplicate(self, key: str, content: str) -> bool:
        """A stored article has the same cleaned title and nearly the same text."""
        with self.connection.cursor() as cursor:
            cursor.execute("SELECT content FROM articles WHERE title_key = %s", (key,))
            return any(is_near_duplicate(content, other) for (other,) in cursor.fetchall())

    def insert(
        self, title: str, content: str, published: datetime | None, url: str, normalized_url: str
    ) -> bool:
        """Save a new article. False when it is already stored: same URL, same text, or a near copy."""
        key = title_key(title)
        if self.is_duplicate(key, content):
            self.duplicates_skipped += 1
            return False
        with self.connection.cursor() as cursor:
            try:
                cursor.execute(
                    """INSERT INTO articles
                       (title, content, published_at, source, url, normalized_url, title_key, content_hash)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    (title, content, published, self.source, url, normalized_url, key, content_hash(content)),
                )
            except pymysql.IntegrityError as error:
                if error.args[0] != 1062:
                    raise
                return False
        return True

    def finish(self, complete: bool, latest: datetime | None) -> None:
        with self.connection.cursor() as cursor:
            if complete:
                cursor.execute(
                    """UPDATE crawl_state SET latest_published_at = %s,
                       last_successful_crawl_at = UTC_TIMESTAMP(), status = 'success'
                       WHERE source = %s""",
                    (latest, self.checkpoint_source),
                )
            else:
                cursor.execute(
                    "UPDATE crawl_state SET status = 'partial' WHERE source = %s", (self.checkpoint_source,)
                )

    def close(self) -> None:
        if self.connection.open:
            self.connection.close()
