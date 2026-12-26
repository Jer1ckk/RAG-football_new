"""Protection for a public site: Ask limits per visitor and per day, and a cache of recent answers.

A hosted language model on a free plan has a small daily quota (about 45 answers on Groq's free
tier), so one visitor must not be able to use it all, and repeated questions should not use it.

Settings (environment or root .env):
    PUBLIC_MODE=on        blocks hand-check edits (see api/app.py)
    ASK_PER_MINUTE=2      answers per visitor per minute (0 = no limit)
    ASK_PER_DAY=10        answers per visitor per UTC day (0 = no limit)
    ASK_DAILY_LIMIT=0     answers for the whole site per UTC day (0 = no limit)
    ASK_CACHE_MINUTES=180 how long a repeated question reuses its answer (0 = off)
State is kept in memory: it resets when the server restarts, which is acceptable for a demo site.
"""

import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone

from dotenv import load_dotenv

from sportsfinder.config import ENV_PATH


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"on", "1", "true", "yes"}


def _number(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def public_mode() -> bool:
    load_dotenv(ENV_PATH, interpolate=False)
    return _flag("PUBLIC_MODE")


class LimitReached(Exception):
    pass


class AskLimiter:
    def __init__(self, per_minute: int = 0, per_day: int = 0, site_per_day: int = 0,
                 clock: Callable[[], float] = time.time):
        self.per_minute, self.per_day, self.site_per_day = per_minute, per_day, site_per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._recent: dict[str, deque[float]] = {}  # visitor -> times of answers in the last minute
        self._daily: dict[str, int] = {}
        self._site = 0
        self._day = None

    @classmethod
    def from_env(cls) -> "AskLimiter":
        load_dotenv(ENV_PATH, interpolate=False)
        return cls(_number("ASK_PER_MINUTE", 2), _number("ASK_PER_DAY", 10), _number("ASK_DAILY_LIMIT", 0))

    def _today(self, now: float):
        return datetime.fromtimestamp(now, timezone.utc).date()

    def check(self, visitor: str) -> None:
        """Count one answer for this visitor, or raise LimitReached with a message for the page."""
        with self._lock:
            now = self.clock()
            if self._today(now) != self._day:  # a new UTC day: every daily count starts over
                self._day, self._daily, self._site = self._today(now), {}, 0
            if self.site_per_day and self._site >= self.site_per_day:
                raise LimitReached("Ask is resting until tomorrow: today's free answers are used up. Search still works.")
            if self.per_day and self._daily.get(visitor, 0) >= self.per_day:
                raise LimitReached(f"You have asked {self.per_day} questions today, the daily limit. Search still works.")
            recent = self._recent.setdefault(visitor, deque())
            while recent and now - recent[0] >= 60:
                recent.popleft()
            if self.per_minute and len(recent) >= self.per_minute:
                wait = int(60 - (now - recent[0])) + 1
                raise LimitReached(f"Too many questions at once. Try again in {wait} seconds.")
            recent.append(now)
            self._daily[visitor] = self._daily.get(visitor, 0) + 1
            self._site += 1

    def status(self) -> dict:
        with self._lock:
            return {"site_today": self._site, "site_per_day": self.site_per_day or None}


class AnswerCache:
    """Finished answers by normalized question, method and recency, for a limited time."""

    def __init__(self, minutes: float = 0, clock: Callable[[], float] = time.time, max_items: int = 500):
        self.seconds = minutes * 60
        self.clock = clock
        self.max_items = max_items
        self._items: dict[tuple, tuple[float, object]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "AnswerCache":
        load_dotenv(ENV_PATH, interpolate=False)
        return cls(_number("ASK_CACHE_MINUTES", 180))

    @staticmethod
    def key(q: str, method: str, recency: bool) -> tuple:
        return re.sub(r"\W+", " ", q.lower()).strip(), method, recency

    def get(self, key: tuple):
        if not self.seconds:
            return None
        with self._lock:
            item = self._items.get(key)
            if item is None or self.clock() - item[0] > self.seconds:
                self._items.pop(key, None)
                return None
            return item[1]

    def put(self, key: tuple, value) -> None:
        if not self.seconds:
            return
        with self._lock:
            if len(self._items) >= self.max_items:
                del self._items[min(self._items, key=lambda k: self._items[k][0])]  # drop the oldest
            self._items[key] = (self.clock(), value)


def client_ip(headers, fallback: str | None) -> str:
    """The visitor's address. Behind a proxy (Render, Caddy) it is the first X-Forwarded-For entry."""
    forwarded = headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or fallback or "unknown"
