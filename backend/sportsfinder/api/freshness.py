"""On-demand top-up: when a search only finds old articles, quickly check the sites for new ones.

Trigger: the newest result is older than STALE_HOURS and no check ran in the last MIN_INTERVAL.
Check: crawl the first listing page of each site (subprocess, hard TIMEOUT seconds).
Articles in MySQL but not yet in the main indexes (from this check or the hourly job) are kept in a
small in-memory BM25 index and shown as "just published" matches, if they were published in the last
FRESH_HOURS and contain enough of the query's words. After a check that found
something, a full index update starts in the background, and the app reloads when it is done.

Settings (root .env): TOPUP=on|off (default on).
"""

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from sportsfinder.config import BACKEND_DIR, ENV_PATH, INDEX_DIR

STALE_HOURS = 6
MIN_INTERVAL = 10 * 60
TIMEOUT = 15
FRESH_HOURS = 48  # older articles can be unindexed too (a late crawl), but they are not news
# Words that say "give me news" rather than what about; matching them proves nothing.
GENERIC_WORDS = "latest recent new news today did does football soccer"


def required_matches(terms: int) -> int:
    """How many distinct query terms an article must contain: all of 1-2, two thirds of longer queries."""
    return terms if terms <= 2 else math.ceil(terms * 2 / 3)


def crawl_first_pages(timeout: int = TIMEOUT) -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "scrapy", "crawlall", "--live-soccernews", "--live-goal",
             "--max-pages", "1", "-L", "WARNING"],
            cwd=BACKEND_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "timeout"  # articles saved before the cut-off are already in MySQL
    return "ok" if result.returncode == 0 else "partial"


def indexed_max_id(index_dir: Path = INDEX_DIR) -> int:
    path = index_dir / "bm25" / "manifest.json"
    return json.loads(path.read_text())["max_article_id"] if path.exists() else 0


def unindexed_articles(after_id: int) -> list:
    from sportsfinder.indexing import corpus

    connection = corpus.connect()
    try:
        return list(corpus.iter_articles(connection, min_id=after_id))
    finally:
        connection.close()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _age(published: datetime) -> timedelta:
    return _now() - (published if published.tzinfo else published.replace(tzinfo=timezone.utc))


class TopUp:
    def __init__(self, crawl: Callable[[], str] = crawl_first_pages,
                 indexed_max: Callable[[], int] = indexed_max_id,
                 load_unindexed: Callable[[int], list] = unindexed_articles,
                 on_new: Callable[[], None] | None = None,
                 min_interval: float = MIN_INTERVAL, stale_hours: float = STALE_HOURS,
                 clock: Callable[[], float] = time.monotonic):
        self.crawl, self.indexed_max, self.load_unindexed, self.on_new = crawl, indexed_max, load_unindexed, on_new
        self.min_interval, self.stale = min_interval, timedelta(hours=stale_hours)
        self.clock = clock
        self._lock = threading.Lock()
        self._last_check: float | None = None
        self.state = {"last_checked": None, "last_result": None, "new_articles": 0}
        self._pool: list = []
        self._pool_index = None
        self._pool_terms: dict[int, set[str]] = {}
        self._pool_after: int | None = None

    @classmethod
    def from_env(cls, on_new=None) -> "TopUp | None":
        load_dotenv(ENV_PATH, interpolate=False)
        return cls(on_new=on_new) if os.getenv("TOPUP", "on").strip().lower() not in {"off", "0", "false"} else None

    # ---- deciding ----
    def is_stale(self, published: list[datetime | None]) -> bool:
        dates = [d for d in published if d is not None]
        if not dates:
            return True
        return _age(max(dates)) > self.stale

    def due(self) -> bool:
        return self._last_check is None or self.clock() - self._last_check >= self.min_interval

    # ---- checking ----
    def check(self) -> bool:
        """Crawl the first pages now. False if another check is running (callers never wait)."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self._last_check = self.clock()
            before = {a.id for a in self._pool}
            result = self.crawl()
            self.refresh_pool(force=True)
            new = [a for a in self._pool if a.id not in before]
            self.state.update(last_checked=_now().isoformat(timespec="seconds"), last_result=result,
                              new_articles=len(new))
            if new and self.on_new:
                self.on_new()
        finally:
            self._lock.release()
        return True

    def maybe_check(self, published: list[datetime | None]) -> bool:
        return self.is_stale(published) and self.due() and self.check()

    # ---- the in-memory index of articles the main indexes do not have yet ----
    def refresh_pool(self, force: bool = False) -> None:
        after = self.indexed_max()
        if not force and after == self._pool_after:
            return
        self._pool = self.load_unindexed(after)
        self._pool_after = after
        self._pool_index = None
        if self._pool:
            from sportsfinder.indexing.preprocess import DEFAULT_ANALYZER, document_text
            from sportsfinder.retrieval.bm25 import Bm25Retriever

            self._pool_index = Bm25Retriever.build((a.id, document_text(a.title, a.content)) for a in self._pool)
            self._pool_terms = {a.id: set(DEFAULT_ANALYZER(document_text(a.title, a.content))) for a in self._pool}

    def search(self, query: str, k: int = 3, exclude: set[int] = frozenset()) -> list[tuple[object, float]]:
        self.refresh_pool()
        if self._pool_index is None:
            return []
        from sportsfinder.indexing.preprocess import DEFAULT_ANALYZER

        words = set(DEFAULT_ANALYZER(query))
        terms = words - set(DEFAULT_ANALYZER(GENERIC_WORDS)) or words
        needed = required_matches(len(terms))
        limit = timedelta(hours=FRESH_HOURS)
        eligible = {a.id: a for a in self._pool
                    if a.id not in exclude and a.published_at and _age(a.published_at) <= limit
                    and len(terms & self._pool_terms[a.id]) >= needed}
        if not eligible:
            return []
        hits = self._pool_index.search(query, len(self._pool))
        return [(eligible[h.article_id], h.score) for h in hits if h.score > 0 and h.article_id in eligible][:k]

    def status(self) -> dict:
        return {**self.state, "unindexed_articles": len(self._pool)}
