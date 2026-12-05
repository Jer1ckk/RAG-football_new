from collections.abc import AsyncIterator, Iterator
from urllib.parse import urlsplit

from scrapy import Request
from scrapy.http import HtmlResponse

from ..urls import normalize_url
from .live import LiveSpider


class GoalSpider(LiveSpider):
    """Collect GOAL Singapore articles from saved HTML or an approved live crawl."""

    name = "goal"
    source = "GOAL"
    allowed_domains = ["www.goal.com"]
    start_urls = ["https://www.goal.com/en-sg"]
    robots_url = "https://www.goal.com/robots.txt"
    locale_url = "https://www.goal.com/en-sg/"
    news_path = "/en-sg/news"
    lists_path = "/en-sg/lists"
    snapshot_base_url = "https://www.goal.com/en-sg/news"

    def __init__(
        self, listing: str | None = None, articles: str | None = None,
        *, live: str = "0", start_page: str | None = None, **kwargs: object
    ) -> None:
        super().__init__(listing, articles, **kwargs)
        if live not in {"0", "1"} or (live == "1" and self.listing is not None):
            raise ValueError("Use -a live=1 for live collection or supply listing and articles for saved HTML.")
        self.runs_live = live == "1"
        if self.runs_live:
            self.checkpoint_source = "GOAL live news"
        if start_page is not None:
            if not self.runs_live or not start_page.isascii() or not start_page.isdecimal():
                raise ValueError("Use -a start_page=N with -a live=1 and a positive page number.")
            page = int(start_page)
            if page < 1:
                raise ValueError("start_page must be at least 1.")
            self.start_urls = [self.snapshot_base_url if page == 1 else f"{self.snapshot_base_url}/{page}"]

    async def start(self) -> AsyncIterator[Request | dict[str, str | None]]:
        if not self.runs_live and self.listing is None:
            self.logger.error("Supply saved listing and article files or pass -a live=1.")
            return
        async for result in super().start():
            yield result

    def parse(self, response: HtmlResponse) -> Iterator[Request]:
        if urlsplit(response.url).path.rstrip("/") == "/en-sg":
            self._check_access(response)
            for href in response.css("a[href]::attr(href)").getall():
                url = self._article_link(response, href)
                if url and urlsplit(url).path.rstrip("/") == self.news_path:
                    yield Request(normalize_url(url), callback=self.parse, errback=self.request_failed)
                    return
            self.logger.warning("GOAL homepage has no link to the Singapore news listing.")
            self.mark_failure()
            return

        self.logger.info("Checking GOAL news listing %s", response.url)
        yield from super().parse(response)

    def _article_link(self, response: HtmlResponse, href: str | None) -> str | None:
        url = super()._article_link(response, href)
        if url is None or not url.startswith(self.locale_url):
            return None
        path = urlsplit(url).path
        if self.runs_live and path != self.news_path and not path.startswith(
            (f"{self.news_path}/", f"{self.lists_path}/")
        ):
            return None
        return url
