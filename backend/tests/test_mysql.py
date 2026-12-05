"""Opt-in integration test against an empty disposable MySQL schema."""

import json
import os
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymysql
from dotenv import dotenv_values

from sportsfinder.crawler.storage import ArticleStorage
from tests.test_soccernews import FIRST, OLDER, ROBOTS, SECOND, SEED, FixtureDownloader


ORIGIN = "https://www.soccernews.com"
NEWER = f"{ORIGIN}/New/"
LATE = f"{ORIGIN}/late/"
OUTSIDE = f"{ORIGIN}/outside/"
ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
GOAL_URL = "https://www.goal.com/en-sg/lists/example/blt123"


def run_soccernews(config: str, phase: str) -> None:
    from scrapy.crawler import CrawlerProcess
    from scrapy.utils.project import get_project_settings

    from sportsfinder.crawler.spiders.soccernews import SoccerNewsSpider

    def link(url: str, date: str = "") -> str:
        return f'<div><a class="story-link" href="{url}">Article</a><time datetime="{date}"></time></div>'

    def article(title: str, date: str) -> str:
        return f'<h1>{title}</h1><time datetime="{date}"></time><div class="body"><p>Body</p></div>'

    FixtureDownloader.responses[SEED] = (
        link(f"{FIRST}?utm_source=feed#headline")
        + link(f"{FIRST}?utm_source=duplicate")
        + link(OUTSIDE, "2025-12-31")
        + link(f"{ORIGIN}/excluded/")
        + ('<a rel="next" href="?page=2">Next</a>')
    )
    FixtureDownloader.responses[f"{FIRST}?utm_source=feed"] = FixtureDownloader.responses[FIRST]
    if phase != "initial":
        FixtureDownloader.responses[SEED] += link(NEWER, "2026-01-05")
        FixtureDownloader.responses[NEWER] = article("New", "2026-01-05T01:30:00+07:00")
    if phase == "partial":
        del FixtureDownloader.responses[OLDER]
    if phase == "resume":
        FixtureDownloader.responses[OLDER] += link(LATE, "2026-01-01")
        FixtureDownloader.responses[LATE] = article("Late", "2026-01-01T02:30:00Z")

    settings = get_project_settings()
    middlewares = settings.getdict("DOWNLOADER_MIDDLEWARES")
    middlewares[FixtureDownloader] = 900
    settings.set("DOWNLOADER_MIDDLEWARES", middlewares)
    settings.set("DOWNLOAD_DELAY", 0)
    settings.set("AUTOTHROTTLE_ENABLED", False)
    settings.set("LOG_ENABLED", False)
    process = CrawlerProcess(settings)
    crawler = process.create_crawler(SoccerNewsSpider)
    arguments = {"config": config, "date_from": "2026-01-01"}
    if phase == "initial":
        arguments["date_to"] = "2026-01-02"
    process.crawl(crawler, **arguments)
    process.start(install_signal_handlers=False)
    print(json.dumps(FixtureDownloader.fetched))


@unittest.skipUnless(os.environ.get("SPORTSFINDER_TEST_MYSQL") == "1", "requires a disposable MySQL schema")
class MySQLCrawlTests(unittest.TestCase):
    def test_both_sources_and_restart(self):
        environment = os.environ.copy()
        config = dotenv_values(PROJECT_ROOT / ".env", interpolate=False)
        for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"):
            if name not in environment and config.get(name) is not None:
                environment[name] = config[name]

        db = pymysql.connect(
            host=environment["DB_HOST"], port=int(environment["DB_PORT"]),
            user=environment["DB_USER"], password=environment["DB_PASSWORD"],
            database=environment["DB_NAME"], autocommit=True,
        )
        self.addCleanup(db.close)

        def query(sql, args=()):
            with db.cursor() as cursor:
                cursor.execute(sql, args)
                return cursor.fetchall()

        self.assertEqual(query("SELECT id FROM articles LIMIT 1"), (), "Use an empty disposable schema.")
        self.assertEqual(query("SELECT source FROM crawl_state LIMIT 1"), (), "Use an empty disposable schema.")

        def run(*args, env=environment):
            return subprocess.run(
                [sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
            )

        with TemporaryDirectory() as temp:
            selectors = Path(temp) / "soccernews.json"
            selectors.write_text(json.dumps({
                "listing_date_xpath": "../time/@datetime",
                "selectors": {
                    "article_links": "a.story-link::attr(href)", "next_page": 'a[rel="next"]::attr(href)',
                    "title": "h1::text", "content": "div.body > p", "date": "time::attr(datetime)",
                },
            }))

            def soccernews(phase):
                result = run(
                    "-c", "import sys; from tests.test_mysql import run_soccernews; run_soccernews(*sys.argv[1:])",
                    str(selectors), phase,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return json.loads(result.stdout)

            self.assertCountEqual(
                soccernews("initial"), [ROBOTS, SEED, f"{FIRST}?utm_source=feed", OLDER, SECOND]
            )
            self.assertEqual(query("SELECT url, normalized_url, published_at FROM articles ORDER BY id"), (
                (f"{FIRST}?utm_source=feed#headline", FIRST, datetime(2026, 1, 2, 20, 15)),
                (SECOND, SECOND, None),
            ))

            listing = Path(temp) / "goal-listing.html"
            listing.write_text(f"""
                <div class="component-news-archive"><div data-testid="article-card">
                <a data-testid="card-title-url" href="{GOAL_URL}">Originals</a>
                </div></div>
            """)
            article = Path(temp) / "goal-article.html"
            original_goal_url = f"{GOAL_URL}?utm_source=archive"
            article.write_text(f"""
                <link rel="canonical" href="{original_goal_url}">
                <h1 class="fco-original-headline__title">Originals</h1>
                <div class="fco-original-meta-info"><time datetime="2026-01-03T10:15:00+08:00"></time></div>
                <div class="fco-original-slide-body"><div class="fco-json-rte-article-body">
                <p>First paragraph.</p><p>Second paragraph.</p>
                </div></div>
            """)
            goal_args = ("-m", "scrapy", "crawl", "goal", "-a", f"listing={listing}", "-a", f"articles={article}")
            goal = run(*goal_args)
            self.assertEqual(goal.returncode, 0, goal.stderr)
            self.assertIn("'mysql/articles_inserted': 1", goal.stderr)
            self.assertEqual(
                query("SELECT url, normalized_url, published_at FROM articles WHERE source = 'GOAL'"),
                ((original_goal_url, GOAL_URL, datetime(2026, 1, 3, 2, 15)),),
            )
            goal_repeat = run(*goal_args)
            self.assertIn("'mysql/articles_already_collected': 1", goal_repeat.stderr)
            self.assertNotIn("mysql/articles_inserted", goal_repeat.stderr)
            goal_checkpoint = query("SELECT * FROM crawl_state WHERE source = 'GOAL'")
            self.assertEqual(goal_checkpoint[0][1], datetime(2026, 1, 3, 2, 15))
            self.assertEqual(goal_checkpoint[0][3], "success")

            def soccer_state():
                return query(
                    "SELECT latest_published_at, last_successful_crawl_at, status "
                    "FROM crawl_state WHERE source = 'SoccerNews'"
                )[0]

            initial = soccer_state()
            self.assertEqual(initial[0], datetime(2026, 1, 2, 20, 15))
            self.assertEqual(initial[2], "success")
            self.assertCountEqual(soccernews("partial"), [ROBOTS, SEED, NEWER, OLDER])
            self.assertEqual(soccer_state(), (*initial[:2], "partial"))
            self.assertCountEqual(soccernews("resume"), [ROBOTS, SEED, OLDER, LATE])
            self.assertEqual(soccer_state()[0], datetime(2026, 1, 4, 18, 30))
            self.assertEqual(soccer_state()[2], "success")
            self.assertEqual(query("SELECT * FROM crawl_state WHERE source = 'GOAL'"), goal_checkpoint)
            self.assertEqual(query("SELECT COUNT(*) FROM articles"), ((5,),))

            with patch.dict(os.environ, environment, clear=True):
                storage = ArticleStorage("SoccerNews")
                try:
                    self.assertFalse(storage.insert("Replacement", "Body", None, FIRST, FIRST))
                    self.assertEqual(query("SELECT title FROM articles WHERE normalized_url = %s", (FIRST,)), (
                        ("First report",),
                    ))
                finally:
                    storage.finish(True, storage.checkpoint)
                    storage.close()

            # Verify file loading in a subprocess without copying the user's project .env.
            test_env_file = Path(temp) / ".env"
            test_env_file.write_text("\n".join(
                f"{name}={json.dumps(environment[name])}"
                for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD")
            ))
            clean = {name: value for name, value in environment.items() if not name.startswith("DB_")}
            result = run(
                "-c", "import sys; from pathlib import Path; "
                "from sportsfinder.crawler import storage; storage.ENV_PATH = Path(sys.argv[1]); "
                "db = storage.ArticleStorage('test-dotenv'); db.close()",
                str(test_env_file), env=clean,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            result = run(*goal_args, env={**environment, "DB_USER": "missing_crawler_test_user"})
            self.assertIn("MySQL connection failed", result.stderr)
            self.assertIn("DB_PASSWORD in .env", result.stderr)
