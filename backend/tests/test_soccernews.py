import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scrapy import Request
from scrapy.crawler import CrawlerProcess
from scrapy.http import HtmlResponse
from scrapy.utils.project import get_project_settings

from sportsfinder.crawler.spiders.soccernews import SoccerNewsSpider


ORIGIN = "https://www.soccernews.com"
SEED = f"{ORIGIN}/news/"
OLDER = f"{SEED}?page=2"
FIRST = f"{ORIGIN}/sample-one/100/"
SECOND = f"{ORIGIN}/sample-two/200/"
ROBOTS = f"{ORIGIN}/robots.txt"


class FixtureDownloader:
    fetched: list[str] = []
    denied_url = ""
    denied_status = 403
    responses = {
        ROBOTS: "User-agent: SportsFinderBot\nDisallow: /excluded/\n",
        SEED: f"""
          <a class="story-link" href="{FIRST}?utm_source=feed">First story</a>
          <a class="story-link" href="{FIRST}#title">Duplicate</a>
          <a class="story-link" href="/excluded/">Robots disallows</a>
          <a class="story-link" href="https://offsite.invalid/report/">Offsite</a>
          <a rel="next" href="?page=2">Older news</a>
        """,
        OLDER: f'<a class="story-link" href="{SECOND}">Second story</a>',
        FIRST: """
          <nav>Navigation</nav>
          <h1>First report</h1>
          <time datetime="2026-01-02T20:15:00Z"></time>
          <div class="body">
            <p>First paragraph of the <strong>match report</strong>.</p>
            <aside><p>Related and advertised content</p></aside>
            <p>Second paragraph.</p>
          </div>
          <footer>Footer</footer>
        """,
        SECOND: '<h1>Second report</h1><div class="body"><p>Another match.</p></div>',
    }

    def process_request(self, request: Request, **kwargs: object) -> HtmlResponse:
        self.fetched.append(request.url)
        if request.url == self.denied_url:
            return HtmlResponse(request.url, status=self.denied_status)
        body = self.responses.get(request.url)
        status = 404 if body is None else 200
        return HtmlResponse(request.url, status=status, body=body or "", encoding="utf-8")


def run_fixture_crawl(max_articles: str, denied: str, status: str) -> None:
    FixtureDownloader.denied_url = denied
    FixtureDownloader.denied_status = int(status)

    with TemporaryDirectory() as folder:
        config = Path(folder) / "site.json"
        config.write_text(json.dumps({"selectors": {
            "article_links": "a.story-link::attr(href)",
            "next_page": 'a[rel="next"]::attr(href)',
            "title": "h1::text",
            "content": "div.body > p",
            "date": "time::attr(datetime)",
        }}), encoding="utf-8")
        output = Path(folder) / "sports.jsonl"
        settings = get_project_settings()
        middlewares = settings.getdict("DOWNLOADER_MIDDLEWARES")
        middlewares[FixtureDownloader] = 900
        settings.set("DOWNLOADER_MIDDLEWARES", middlewares)
        settings.set("FEEDS", {str(output): {"format": "jsonlines"}})
        settings.set("LOG_ENABLED", False)

        process = CrawlerProcess(settings)
        crawler = process.create_crawler(SoccerNewsSpider)
        process.crawl(crawler, config=str(config), max_articles=max_articles, storage="feed")
        process.start(install_signal_handlers=False)
        feed_text = output.read_text(encoding="utf-8") if output.exists() else ""
        print(json.dumps({
            "items": [json.loads(line) for line in feed_text.splitlines()],
            "fetched": FixtureDownloader.fetched,
            "duplicates": crawler.stats.get_value("dupefilter/filtered", 0),
            "finish_reason": crawler.stats.get_value("finish_reason"),
        }))


class SoccerNewsTests(unittest.TestCase):
    def crawl(self, limit: str, denied: str = "", status: str = "403") -> dict:
        # Twisted's reactor cannot restart after another crawl in the same process.
        result = subprocess.run(
            [sys.executable, "-c", "from tests.test_soccernews import run_fixture_crawl; "
             "import sys; run_fixture_crawl(*sys.argv[1:])", limit, denied, status],
            check=True, capture_output=True, text=True, timeout=20,
        )
        return json.loads(result.stdout)

    def test_discovers_deduplicates_follows_pagination_and_exports_five_fields(self):
        result = self.crawl("3")
        self.assertEqual(set(result["fetched"]), {ROBOTS, SEED, FIRST, OLDER, SECOND})
        self.assertEqual(result["fetched"].count(FIRST), 1)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["items"][0], {
            "title": "First report",
            "content": "First paragraph of the match report. Second paragraph.",
            "date": "2026-01-02",
            "source": "SoccerNews",
            "url": FIRST,
        })
        self.assertEqual(len(result["items"]), 2)
        self.assertIsNone(result["items"][1]["date"])

    def test_enforces_article_limit(self):
        result = self.crawl("1")
        self.assertEqual(len(result["items"]), 1)
        self.assertEqual(result["finish_reason"], "closespider_itemcount")

    def test_stops_if_robots_is_unavailable(self):
        result = self.crawl("1", denied=ROBOTS)
        self.assertEqual(set(result["fetched"]), {ROBOTS})
        self.assertEqual(result["items"], [])
        self.assertEqual(result["finish_reason"], "soccernews_robots_unavailable")

    def test_stops_without_retry_on_rate_limit(self):
        result = self.crawl("1", denied=SEED, status="429")
        self.assertEqual(set(result["fetched"]), {ROBOTS, SEED})
        self.assertEqual(result["fetched"].count(SEED), 1)
        self.assertEqual(result["items"], [])
        self.assertEqual(result["finish_reason"], "soccernews_http_429")
