"""Hourly refresh: crawl both sites live, then add new articles to the indexes.

Runs inside the FastAPI process on a background thread while the app is up. Both steps run
as subprocesses (Scrapy's reactor and the embedding model stay out of the web process), and a
lock prevents overlapping runs. The running app reloads the swapped indexes on its own.

Settings (root .env): REFRESH_MINUTES=60 (0 turns the job off).
Manual run:  python -m sportsfinder.api.scheduler
"""

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timezone

from dotenv import load_dotenv

from sportsfinder.config import BACKEND_DIR, ENV_PATH, INDEX_DIR

CRAWL_TIMEOUT = 30 * 60
UPDATE_TIMEOUT = 30 * 60
CRAWL_MAX_PAGES = "30"  # safety cap; the crawl normally stops after 2 listing pages with nothing new
LOG_PATH = INDEX_DIR / "refresh.log"
INDEX_UPDATE_LOCK = threading.Lock()  # the hourly job and on-demand top-ups never update indexes at once


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run(args: list[str], timeout: int) -> str:
    """Run a step, append its output to the refresh log, and return 'ok' or what went wrong."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {_now()} {' '.join(args[2:])}\n")
        log.flush()
        try:
            result = subprocess.run([sys.executable, *args], cwd=BACKEND_DIR, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"timed out after {timeout // 60} min"
    return "ok" if result.returncode == 0 else f"exit code {result.returncode} (see {LOG_PATH.name})"


def crawl() -> str:
    return _run(["-m", "scrapy", "crawlall", "--live-soccernews", "--live-goal",
                 "--max-pages", CRAWL_MAX_PAGES, "-L", "INFO"], CRAWL_TIMEOUT)


def update_indexes() -> str:
    with INDEX_UPDATE_LOCK:
        return _run(["-m", "sportsfinder.indexing", "update"], UPDATE_TIMEOUT)


class Refresher:
    def __init__(self, interval_minutes: float = 60, crawl: Callable[[], str] = crawl,
                 update: Callable[[], str] = update_indexes):
        self.interval = interval_minutes * 60
        self.crawl, self.update = crawl, update
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.state = {"interval_minutes": interval_minutes, "running": False, "last_started": None,
                      "last_finished": None, "crawl": None, "update": None, "next_run": None}

    @classmethod
    def from_env(cls) -> "Refresher | None":
        load_dotenv(ENV_PATH, interpolate=False)
        minutes = float(os.getenv("REFRESH_MINUTES", "60") or 0)
        return cls(minutes) if minutes > 0 else None

    def run_once(self) -> bool:
        """One crawl + update. Returns False without doing anything if a run is already going."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self.state.update(running=True, last_started=_now())
            # A failed or partial crawl still leaves its saved articles in MySQL, so index them anyway.
            self.state["crawl"] = self.crawl()
            self.state["update"] = self.update()
            self.state["last_finished"] = _now()
        finally:
            self.state["running"] = False
            self._lock.release()
        return True

    def _loop(self) -> None:
        while True:
            self.state["next_run"] = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + self.interval, timezone.utc).isoformat(timespec="seconds")
            if self._stop.wait(self.interval):
                return
            self.run_once()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="refresher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict:
        return dict(self.state)


if __name__ == "__main__":
    refresher = Refresher()
    refresher.run_once()
    print(f"crawl: {refresher.state['crawl']}, update: {refresher.state['update']} (log: {LOG_PATH})")
