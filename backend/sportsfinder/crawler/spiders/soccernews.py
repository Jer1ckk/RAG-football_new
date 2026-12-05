from collections.abc import AsyncIterator

from scrapy import Request

from .live import LiveSpider


class SoccerNewsSpider(LiveSpider):
    name = "soccernews"
    source = "SoccerNews"
    allowed_domains = ["www.soccernews.com"]
    start_urls = ["https://www.soccernews.com/news/"]
    robots_url = "https://www.soccernews.com/robots.txt"

    def __init__(self, config: str | None = None, **kwargs: object) -> None:
        super().__init__(config=config, **kwargs)
        if self.listing is not None:
            self.checkpoint_source = "SoccerNews snapshots"

    async def start(self) -> AsyncIterator[Request | dict[str, str | None]]:
        if self.config is None and self.runs_live:
            self.logger.warning("Supply verified SoccerNews selectors with -a config=<path>.")
            return
        async for result in super().start():
            yield result
