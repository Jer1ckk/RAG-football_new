import asyncio
from random import randint

from scrapy import Request
from scrapy.crawler import Crawler
from scrapy.exceptions import IgnoreRequest
from scrapy.utils.defer import maybe_deferred_to_future
from twisted.internet.task import deferLater

from .urls import is_allowed_url


class AllowedDomainMiddleware:
    """Require explicit hostnames, including for requests created by redirects."""

    def __init__(self, crawler: Crawler) -> None:
        self.crawler = crawler

    @classmethod
    def from_crawler(cls, crawler: Crawler) -> "AllowedDomainMiddleware":
        return cls(crawler)

    def process_request(self, request: Request, **kwargs: object) -> None:
        if not is_allowed_url(request.url, self.crawler.spider.allowed_domains):
            raise IgnoreRequest(f"Unconfigured hostname in request to {request.url}")


class BatchPauseMiddleware:
    """Delay new downloads while a live spider is between article batches."""

    def __init__(self, crawler: Crawler) -> None:
        self.crawler = crawler
        self.article_requests = 0
        self.pause_pending = False

    @classmethod
    def from_crawler(cls, crawler: Crawler) -> "BatchPauseMiddleware":
        return cls(crawler)

    async def process_request(self, request: Request, **kwargs: object) -> None:
        if self.pause_pending:
            self.pause_pending = False
            await self._pause()
        if "original_article_url" in request.meta:
            self.article_requests += 1
            self.pause_pending = self.article_requests % 50 == 0

    async def _pause(self) -> None:
        seconds = randint(30, 60)
        self.crawler.spider.logger.info(
            "Reached %d article requests. Waiting %d seconds before continuing.",
            self.article_requests, seconds,
        )
        if not self.crawler.settings.getbool("TWISTED_REACTOR_ENABLED", True):
            await asyncio.sleep(seconds)
        else:
            from twisted.internet import reactor

            await maybe_deferred_to_future(deferLater(reactor, seconds, lambda: None))
