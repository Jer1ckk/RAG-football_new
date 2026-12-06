from collections.abc import AsyncIterator, Iterator
from typing import Self
from urllib.parse import urldefrag, urlsplit

from scrapy import Request
from scrapy.crawler import Crawler
from scrapy.exceptions import CloseSpider, IgnoreRequest
from scrapy.http import HtmlResponse
from twisted.python.failure import Failure

from ..storage import publication_utc
from ..urls import is_allowed_url, normalize_url
from .snapshots import SnapshotSpider


STOP_AFTER_EMPTY_PAGES = 2  # listing pages in a row that added no new article


class LiveSpider(SnapshotSpider):
    """Shared discovery, access checks, and parsing for live collection."""

    robots_url: str
    snapshot_base_url: str | None = None
    handle_httpstatus_list = [401, 403, 429]
    custom_settings = {
        "FEED_EXPORT_FIELDS": ["title", "content", "date", "source", "url"],
        "FEED_STORE_EMPTY": False,
        "CONCURRENT_REQUESTS": 1,
        "REDIRECT_ENABLED": False,
        "METAREFRESH_ENABLED": False,
        "RETRY_ENABLED": False,
    }

    def __init__(
        self, listing: str | None = None, articles: str | None = None,
        max_pages: str | None = None, **kwargs: object
    ) -> None:
        super().__init__(listing, articles, **kwargs)
        self.max_pages = int(max_pages) if max_pages is not None else None
        if self.max_pages is not None and self.max_pages < 1:
            raise ValueError("max_pages must be a positive integer")
        self.pages_seen = 0
        self.empty_pages = 0
        self.inserted_before_page = 0
        self.articles_emitted = 0
        self.runs_live = self.listing is None

    @classmethod
    def from_crawler(cls, crawler: Crawler, *args: object, **kwargs: object) -> Self:
        spider = super().from_crawler(crawler, *args, **kwargs)
        if spider.runs_live and not crawler.settings.getbool("ROBOTSTXT_OBEY"):
            raise ValueError(f"The {spider.source} spider requires ROBOTSTXT_OBEY")
        if spider.runs_live and spider.max_articles is not None:
            crawler.settings.set("CLOSESPIDER_ITEMCOUNT", spider.max_articles, priority="spider")
        return spider

    async def start(self) -> AsyncIterator[Request | dict[str, str | None]]:
        site = self.load_config()
        if self.listing is not None:
            async for record in self.import_snapshots(self.snapshot_base_url or self.start_urls[0]):
                yield record
            return

        self.listing_date_xpath = site.get("listing_date_xpath")
        if self.listing_date_xpath and not self.selectors["article_links"].endswith("::attr(href)"):
            raise ValueError("listing_date_xpath requires article_links to end in ::attr(href).")
        if self.use_mysql:
            self.open_storage()
        yield Request(
            self.robots_url, callback=self.parse_robots, errback=self.request_failed,
            meta={"handle_httpstatus_all": True},
        )

    def parse_robots(self, response: HtmlResponse) -> Iterator[Request]:
        # The built-in middleware still evaluates the robots rules on each page request.
        if response.status != 200:
            self.logger.warning("%s robots.txt returned HTTP %d", self.source, response.status)
            raise CloseSpider(f"{self.name}_robots_unavailable")
        for url in self.start_urls:
            yield Request(normalize_url(url), callback=self.parse, errback=self.request_failed)

    def parse(self, response: HtmlResponse) -> Iterator[Request]:
        self._check_access(response)
        if self.max_articles is not None and self.articles_emitted >= self.max_articles:
            return

        follow_next = self._count_listing_page(response)

        link_selector = self.selectors["article_links"]
        use_listing_dates = self.storage is not None and self.listing_date_xpath
        if use_listing_dates:
            link_selector = link_selector.removesuffix("::attr(href)")
        links = response.css(link_selector)
        if not links:
            self.logger.warning("No %s article links matched at %s", self.source, response.url)
            self.mark_failure()
        self.scan_complete = True
        # Give queued articles priority over the next listing page.
        for link in links:
            href = link.attrib.get("href") if use_listing_dates else link.get()
            url = self._article_link(response, href)
            if url is None:
                continue
            priority = 1
            if self.storage is not None:
                published = None
                if use_listing_dates:
                    published = publication_utc(self._parse_date(link.xpath(self.listing_date_xpath).get()))
                if not self.in_window(published) or self.already_collected(url):
                    continue
                if published is not None and (self.storage.checkpoint is None or published > self.storage.checkpoint):
                    priority = 2
            yield Request(
                urldefrag(url).url if self.storage is not None else normalize_url(url),
                callback=self.parse_article, errback=self.request_failed,
                priority=priority, meta={"original_article_url": url},
            )
        if not follow_next:
            return
        if selector := self.selectors.get("next_page"):
            for href in response.css(selector).getall():
                if url := self._article_link(response, href):
                    yield Request(normalize_url(url), callback=self.parse, errback=self.request_failed)

    def _count_listing_page(self, response: HtmlResponse) -> bool:
        """Decide whether to follow this listing page's "next" link.

        Article requests outrank listing pages, so by the time page N arrives the articles
        of page N-1 have been handled. When pages keep adding nothing (all already stored,
        outside the date window or duplicates), the crawl has reached old news and stops.
        GOAL listings carry no dates, so this is what ends a GOAL crawl.
        """
        self.pages_seen += 1
        if self.storage is not None:
            inserted = self.crawler.stats.get_value("mysql/articles_inserted", 0)
            if self.pages_seen > 1:
                self.empty_pages = 0 if inserted > self.inserted_before_page else self.empty_pages + 1
            self.inserted_before_page = inserted
            if self.empty_pages >= STOP_AFTER_EMPTY_PAGES:
                self.logger.info("%s: %d listing pages without new articles, stopping at %s",
                                 self.source, self.empty_pages, response.url)
                return False
        if self.max_pages is not None and self.pages_seen >= self.max_pages:
            self.logger.info("%s: reached max_pages=%d at %s", self.source, self.max_pages, response.url)
            return False
        return True

    def request_failed(self, failure: Failure) -> None:
        # Scrapy's robots middleware rejects disallowed article requests before fetching.
        if (
            failure.type is IgnoreRequest and failure.getErrorMessage() == "Forbidden by robots.txt"
            and "original_article_url" in failure.request.meta
        ):
            return
        self.mark_failure()
        self.logger.warning("%s request failed for %s: %s", self.source, failure.request.url, failure.getErrorMessage())

    def parse_article(self, response: HtmlResponse) -> dict[str, str | None] | None:
        self._check_access(response)
        if self.max_articles is not None and self.articles_emitted >= self.max_articles:
            return None

        original_url = response.meta.get("original_article_url", response.url) if response.request else response.url
        if record := self.parse_record(response, original_url):
            self.articles_emitted += 1  # Scrapy may finish in-flight requests after closing starts.
            self.logger.info("Articles collected this run %d", self.articles_emitted)
            record["url"] = normalize_url(response.url)
            return record
        return None

    def _article_link(self, response: HtmlResponse, href: str | None) -> str | None:
        if not href or not href.strip() or href.lstrip().startswith("#"):
            return None
        try:
            url = response.urljoin(href)
            if is_allowed_url(url, self.allowed_domains):
                parts = urlsplit(url)
                if parts.scheme == "https" and parts.port is None:
                    return url
        except ValueError:
            return None
        return None

    def _check_access(self, response: HtmlResponse) -> None:
        if response.status in self.handle_httpstatus_list:
            self.logger.warning("%s declined access at %s with HTTP %d", self.source, response.url, response.status)
            raise CloseSpider(f"{self.name}_http_{response.status}")
