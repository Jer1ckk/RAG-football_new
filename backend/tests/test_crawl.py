import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scrapy import Request
from scrapy.crawler import CrawlerProcess
from scrapy.http import HtmlResponse
from scrapy.utils.project import get_project_settings

from sportsfinder.crawler.spiders.sports import SportsSpider


ORIGIN = "https://sports.example.invalid"


class FixtureDownloaderMiddleware:
    """Answer every request from fixtures so this test cannot access the network."""

    fetched: list[str] = []
    pages = {
        f"{ORIGIN}/robots.txt": "User-agent: SportsFinderBot\nDisallow: /blocked\n",
        f"{ORIGIN}/football/": """
            <a data-article-link href="/first?utm_source=one">First</a>
            <a data-article-link href="/first?utm_source=two#top">Duplicate</a>
            <a data-article-link href="/blocked">Robots exclusion</a>
            <a data-article-link href="https://outside.example.invalid/third">Offsite</a>
            <a data-article-link href="/redirect">Redirect to unlisted subdomain</a>
            <a data-next-page href="?page=2">Next</a>
        """,
        f"{ORIGIN}/football/?page=2": """
            <a data-article-link href="/second">Second</a>
            <a data-next-page href="/football/">Back to first page</a>
        """,
        f"{ORIGIN}/first?utm_source=one": """
            <h1 data-article-title>First match</h1>
            <meta name="description" content="Match recap">
            <time data-article-date datetime="2026-01-12">12 Jan</time>
            <div data-article-body><p>A <strong>café</strong> hosted the match.</p></div>
        """,
        f"{ORIGIN}/second": """
            <h1 data-article-title>Second match</h1>
            <div data-article-body><p>Another match recap.</p></div>
        """,
    }

    def process_request(self, request: Request, **kwargs: object) -> HtmlResponse:
        self.fetched.append(request.url)
        if request.url == f"{ORIGIN}/redirect":
            return HtmlResponse(
                request.url,
                status=302,
                headers={"Location": "https://news.sports.example.invalid/third"},
            )
        body = self.pages.get(request.url)
        return HtmlResponse(
            request.url,
            status=200 if body is not None else 404,
            body=body or "",
            encoding="utf-8",
        )


class OfflineCrawlTests(unittest.TestCase):
    def test_crawl_discovers_articles_and_exports_jsonl(self):
        FixtureDownloaderMiddleware.fetched.clear()
        project_root = Path(__file__).resolve().parents[1]
        site = json.loads((project_root / "config/crawl.example.json").read_text(encoding="utf-8"))
        site["start_urls"].append(f"{ORIGIN}/football/#duplicate-seed")

        with TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "site.json"
            config.write_text(json.dumps(site), encoding="utf-8")
            output = Path(temp_dir) / "sports.jsonl"

            settings = get_project_settings()
            middlewares = settings.getdict("DOWNLOADER_MIDDLEWARES")
            middlewares[FixtureDownloaderMiddleware] = 900
            settings.set("DOWNLOADER_MIDDLEWARES", middlewares)
            settings.set("FEEDS", {str(output): {"format": "jsonlines"}})
            settings.set("LOG_ENABLED", False)

            process = CrawlerProcess(settings)
            crawler = process.create_crawler(SportsSpider)
            process.crawl(crawler, config=str(config))
            process.start(install_signal_handlers=False)

            self.assertEqual(crawler.stats.get_value("finish_reason"), "finished")
            self.assertEqual(crawler.stats.get_value("dupefilter/filtered"), 3)
            self.assertEqual(crawler.stats.get_value("robotstxt/forbidden"), 1)
            self.assertCountEqual(
                FixtureDownloaderMiddleware.fetched,
                [
                    f"{ORIGIN}/robots.txt", f"{ORIGIN}/football/", f"{ORIGIN}/football/?page=2",
                    f"{ORIGIN}/first?utm_source=one", f"{ORIGIN}/second", f"{ORIGIN}/redirect",
                ],
            )

            raw_feed = output.read_text(encoding="utf-8")
            items = {item["title"]: item for item in map(json.loads, raw_feed.splitlines())}
            self.assertIn("café", raw_feed)
            self.assertEqual(set(items), {"First match", "Second match"})
            first = items["First match"]
            self.assertEqual(set(first), {
                "id", "title", "description", "content", "date", "source", "url", "category"
            })
            self.assertEqual(first["url"], f"{ORIGIN}/first")
            self.assertEqual(first["source"], "sports.example.invalid")
            self.assertEqual(first["content"], "A café hosted the match.")
            self.assertEqual(first["description"], "Match recap")
            self.assertEqual(first["date"], "2026-01-12")
            self.assertEqual(first["category"], "Football")
            self.assertIsNone(items["Second match"]["date"])
