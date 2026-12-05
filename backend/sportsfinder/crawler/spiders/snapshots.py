"""Shared selector configuration and saved HTML import."""

import json
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path

from scrapy.http import HtmlResponse

from ..urls import normalize_url
from .incremental import IncrementalSpider


class SnapshotSpider(IncrementalSpider):
    def __init__(
        self, listing: str | None = None, articles: str | None = None,
        *, config: str | None = None, **kwargs: object
    ) -> None:
        super().__init__(**kwargs)
        if (listing is None) != (articles is None):
            raise ValueError("Supply both -a listing= and -a articles= for saved HTML.")
        self.config = Path(config) if config is not None else None
        self.listing = Path(listing) if listing is not None else None
        self.articles = Path(articles) if articles is not None else None
        self.selectors: dict[str, str] = {}

    def load_config(self) -> dict:
        config = self.config or Path(__file__).resolve().parents[3] / "config" / f"{self.name}.example.json"
        try:
            site = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot load {self.name} config {config}: {error}") from None

        selectors = site.get("selectors") if isinstance(site, dict) else None
        if not isinstance(selectors, dict):
            raise ValueError(f"{config} must contain a selectors object.")
        for field in ("article_links", "title", "content"):
            selector = selectors.get(field)
            if not isinstance(selector, str) or not selector.strip():
                raise ValueError(f"{config} needs a CSS selector for {field}.")

        self.selectors = selectors
        self.date_format = site.get("date_format")
        self.date_xpath = site.get("date_xpath")
        self.content_separator = site.get("content_separator", " ")
        return site

    async def import_snapshots(self, base_url: str) -> AsyncIterator[dict[str, str | None]]:
        assert self.listing is not None and self.articles is not None
        if self.use_mysql:
            self.open_storage()
        if (listing := self._load_html(self.listing, base_url)) is None:
            return
        article_urls = {
            normalize_url(url)
            for href in listing.css(self.selectors["article_links"]).getall()
            if (url := self._article_link(listing, href))
        }
        self.logger.info("Found %d article URLs in the %s listing", len(article_urls), self.source)
        if not article_urls:
            return

        files = [self.articles]
        if self.articles.is_dir():
            files = sorted(
                file for file in self.articles.iterdir()
                if file != self.listing and file.is_file() and file.suffix.lower() in {".html", ".htm"}
            )

        seen: set[str] = set()
        emitted = 0
        matched = False
        for file in files:
            if (article := self._load_html(file, base_url)) is None:
                continue
            canonical = article.css('link[rel="canonical"]::attr(href)').get()
            original_url = self._article_link(article, canonical)
            if original_url is None or normalize_url(original_url) not in article_urls:
                self.logger.warning("Article %s has no canonical URL matching the saved listing", file)
                if original_url is None:
                    self.mark_failure()
                continue
            matched = True
            url = normalize_url(original_url)
            if url in seen or self.already_collected(original_url):
                continue
            if record := self.parse_record(article, original_url):
                seen.add(url)
                emitted += 1
                yield record
                if emitted == self.max_articles:
                    return
        self.scan_complete = matched

    def parse_record(self, response: HtmlResponse, original_url: str) -> dict[str, str | None] | None:
        raw_date = self._extract(response, "date")
        published = self._parse_date(raw_date, self.date_format)
        if raw_date and published is None:
            self.logger.warning("Unrecognized %s publication date at %s", self.source, original_url)
        if not self.accepts_publication(published):
            return None

        title = self._extract(response, "title")
        content = self._extract(response, "content", self.content_separator)
        if not title or not content:
            self.logger.warning("Missing %s headline or body at %s", self.source, original_url)
            self.mark_failure()
            return None
        if not self.save_article(title, content, published, original_url):
            return None

        return {
            "title": title,
            "content": content,
            "date": published.date().isoformat() if published else None,
            "source": self.source,
            "url": normalize_url(original_url),
        }

    def _extract(self, response: HtmlResponse, field: str, separator: str = " ") -> str | None:
        if not (selector := self.selectors.get(field)):
            return None
        matches = response.css(selector)
        if field == "date" and self.date_xpath:
            matches = matches.xpath(self.date_xpath)[:1]
        texts = (
            match.root if isinstance(match.root, str) else match.xpath("string(.)").get(default="")
            for match in matches
        )
        return separator.join(text for value in texts if (text := " ".join(value.split()))) or None

    @staticmethod
    def _parse_date(value: str | None, date_format: str | None = None) -> datetime | None:
        if value:
            try:
                return datetime.strptime(value, date_format) if date_format else datetime.fromisoformat(value)
            except ValueError:
                return None
        return None

    def _load_html(self, path: Path, base_url: str) -> HtmlResponse | None:
        try:
            return HtmlResponse(base_url, body=path.read_bytes())
        except OSError as error:
            self.logger.warning("Cannot read snapshot %s (%s)", path, error)
            self.mark_failure()
            return None

    def _article_link(self, response: HtmlResponse, href: str | None) -> str | None:
        raise NotImplementedError
