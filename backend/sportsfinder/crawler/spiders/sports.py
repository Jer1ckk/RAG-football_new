import json
from collections.abc import AsyncIterator, Iterator
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from scrapy import Request, Spider
from scrapy.http import HtmlResponse

from ..items import ArticleItem, Sport
from ..urls import is_allowed_url, normalize_url


class SportsSpider(Spider):
    name = "sports"

    def __init__(self, config: str | None = None, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.start_urls: list[str] = []
        self.allowed_domains: list[str] = []
        if config is None:
            return

        with Path(config).open(encoding="utf-8") as config_file:
            site = json.load(config_file)

        self.allowed_domains = [host.strip().lower() for host in site["allowed_domains"]]
        self.start_urls = site["start_urls"]
        if not self.start_urls or not all(
            is_allowed_url(url, self.allowed_domains) for url in self.start_urls
        ):
            raise ValueError("Configure at least one HTTP(S) seed on an allowed hostname")

        self.category = Sport(site["category"])
        self.selectors: dict[str, str] = site["selectors"]
        for field in ("article_links", "title", "content"):
            if not self.selectors.get(field):
                raise ValueError(f"Missing required CSS selector: {field}")

    async def start(self) -> AsyncIterator[Request]:
        if not self.start_urls:
            self.logger.info("No crawl configuration supplied. Pass -a config=<path> to set seeds.")
        for url in self.start_urls:
            # Yield to Scrapy's scheduler and enable duplicate checks even for seeds.
            yield Request(url, callback=self.parse, dont_filter=False)

    def parse(self, response: HtmlResponse) -> Iterator[Request]:
        """Discover articles and pagination links from a listing page."""
        for field, callback in (("article_links", self.parse_article), ("next_page", self.parse)):
            if selector := self.selectors.get(field):
                for href in response.css(selector).getall():
                    if not href.strip():
                        continue
                    try:
                        url = response.urljoin(href)
                    except ValueError:
                        continue
                    if is_allowed_url(url, self.allowed_domains):
                        yield Request(url, callback=callback)

    def parse_article(self, response: HtmlResponse) -> ArticleItem | None:
        """Extract one article with the selectors for this crawl."""
        title = self._extract(response, "title")
        content = self._extract(response, "content")
        if not title or not content:
            self.logger.warning("Skipping page with missing title or content: %s", response.url)
            return None

        url = normalize_url(response.url)
        return ArticleItem(
            id=sha256(url.encode("utf-8")).hexdigest(),
            title=title,
            description=self._extract(response, "description"),
            content=content,
            date=self._extract(response, "date"),
            source=urlsplit(url).hostname,
            url=url,
            category=self.category.value,
        )

    def _extract(self, response: HtmlResponse, field: str) -> str | None:
        selector = self.selectors.get(field)
        if not selector:
            return None
        return " ".join(" ".join(response.css(selector).getall()).split()) or None
