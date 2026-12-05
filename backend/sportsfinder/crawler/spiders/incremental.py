"""Shared MySQL crawl lifecycle for the two source-specific spiders."""

from datetime import date, datetime, time, timedelta
from typing import Self

from scrapy import Spider, signals
from scrapy.crawler import Crawler

from ..storage import ArticleStorage, publication_utc
from ..urls import normalize_url


def date_boundary(value: str | None, *, end: bool = False) -> datetime | None:
    if value is None:
        return None
    day = date.fromisoformat(value)
    if day.year < 1000:
        raise ValueError("Crawl dates must be in MySQL's DATETIME range.")
    return datetime.combine(day, time.max if end else time.min)


class IncrementalSpider(Spider):
    source: str
    checkpoint_source: str | None = None

    def __init__(
        self, storage: str = "mysql", date_from: str | None = None, date_to: str | None = None,
        overlap_days: str = "2", max_articles: str | None = None, **kwargs: object
    ) -> None:
        super().__init__(**kwargs)
        if storage not in {"mysql", "feed"}:
            raise ValueError("storage must be mysql or feed")
        self.use_mysql = storage == "mysql"
        self.storage: ArticleStorage | None = None
        self.max_articles = int(max_articles) if max_articles is not None else (None if self.use_mysql else 10)
        if self.max_articles is not None and self.max_articles < 1:
            raise ValueError("max_articles must be a positive integer")
        overlap = int(overlap_days)
        if not 0 <= overlap <= 365000:
            raise ValueError("overlap_days must be between 0 and 365000")
        self.overlap = timedelta(days=overlap)
        self.lower = date_boundary(date_from)
        self.upper = date_boundary(date_to, end=True)
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("date_from must be on or before date_to")
        self.latest: datetime | None = None
        self.scan_complete = False
        self.had_failure = False

    @classmethod
    def from_crawler(cls, crawler: Crawler, *args: object, **kwargs: object) -> Self:
        spider = super().from_crawler(crawler, *args, **kwargs)
        crawler.signals.connect(spider.mark_failure, signal=signals.spider_error)
        return spider

    def open_storage(self) -> None:
        self.storage = ArticleStorage(self.source, checkpoint_source=self.checkpoint_source)
        self.latest = self.storage.checkpoint
        if self.latest is not None:
            cutoff = self.latest - min(self.overlap, self.latest - datetime.min)
            self.lower = max(self.lower, cutoff) if self.lower is not None else cutoff
        self.logger.info("MySQL crawl window for %s: %s to %s", self.source, self.lower, self.upper)

    def mark_failure(self) -> None:
        self.had_failure = True

    def in_window(self, published: datetime | None) -> bool:
        return published is None or (
            (self.lower is None or published >= self.lower)
            and (self.upper is None or published <= self.upper)
        )

    def observe(self, published: datetime | None) -> None:
        if published is not None and self.in_window(published):
            if self.latest is None or published > self.latest:
                self.latest = published

    def already_collected(self, url: str) -> bool:
        if self.storage is None:
            return False
        normalized_url = normalize_url(url)
        if len(normalized_url) > 700:
            self.logger.warning("Article URL exceeds the normalized_url column limit: %s", url)
            self.mark_failure()
            return True
        if (existing := self.storage.find(normalized_url)) is not None:
            source, published = existing
            if source == self.source:
                self.observe(published)
            self.crawler.stats.inc_value("mysql/articles_already_collected")
            return True
        return False

    def accepts_publication(self, published: datetime | None) -> bool:
        if self.storage is None or self.in_window(publication_utc(published)):
            return True
        self.crawler.stats.inc_value("mysql/articles_outside_window")
        return False

    def save_article(
        self, title: str, content: str, published: datetime | None, original_url: str
    ) -> bool:
        if self.storage is None:
            return True
        published = publication_utc(published)
        normalized_url = normalize_url(original_url)
        if len(title) > 500 or len(normalized_url) > 700 or len(original_url.encode("utf-8")) > 65535:
            self.logger.warning("Article exceeds a MySQL column limit: %s", original_url)
            self.mark_failure()
            return False
        if self.storage.insert(title, content, published, original_url, normalized_url):
            self.observe(published)
            self.crawler.stats.inc_value("mysql/articles_inserted")
            return True
        self.already_collected(original_url)
        return False

    def closed(self, reason: str) -> None:
        if self.storage is None:
            return
        complete = reason == "finished" and self.scan_complete and not self.had_failure
        try:
            self.storage.finish(complete, self.latest)
            self.crawler.stats.set_value("mysql/checkpoint_status", "success" if complete else "partial")
        finally:
            self.storage.close()
