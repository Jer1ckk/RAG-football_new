import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path

from scrapy.commands import ScrapyCommand
from scrapy.exceptions import UsageError


logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[3]
CONFIG_DIR = BACKEND_DIR / "config"
SNAPSHOT_DIR = BACKEND_DIR.parent / "data" / "raw" / "snapshots"


class Command(ScrapyCommand):
    requires_project = True

    def syntax(self) -> str:
        return "[options]"

    def short_desc(self) -> str:
        return "Refresh SoccerNews and GOAL articles in MySQL"

    def add_options(self, parser: ArgumentParser) -> None:
        super().add_options(parser)
        parser.add_argument("--soccernews-config", default=str(CONFIG_DIR / "soccernews.example.json"))
        parser.add_argument("--goal-config", default=str(CONFIG_DIR / "goal.example.json"))
        parser.add_argument(
            "--live-soccernews", action="store_true", help="Fetch live SoccerNews pages instead of its saved HTML"
        )
        parser.add_argument(
            "--live-goal", action="store_true", help="Fetch live GOAL pages instead of its saved HTML"
        )
        parser.add_argument("--soccernews-listing", default=str(SNAPSHOT_DIR / "soccernews-listing.html"))
        parser.add_argument("--soccernews-articles", default=str(SNAPSHOT_DIR / "soccernews-article.html"))
        parser.add_argument("--goal-listing", default=str(SNAPSHOT_DIR / "goal-listing.html"))
        parser.add_argument("--goal-articles", default=str(SNAPSHOT_DIR / "goal-article.html"))
        parser.add_argument("--date-from", metavar="YYYY-MM-DD", help="Inclusive UTC start date")
        parser.add_argument("--date-to", metavar="YYYY-MM-DD", help="Inclusive UTC end date")
        parser.add_argument("--max-articles", metavar="N", help="Save at most N new articles per source")
        parser.add_argument("--max-pages", metavar="N", help="Read at most N listing pages per live source")
        parser.add_argument(
            "--overlap-days", default="2", help="Days to revisit before each checkpoint (default 2)"
        )

    def run(self, args: list[str], opts: Namespace) -> None:
        if args:
            raise UsageError("crawlall takes options only. See scrapy crawlall --help.")

        process = self.crawler_process
        assert process is not None
        options = {
            "date_from": opts.date_from,
            "date_to": opts.date_to,
            "overlap_days": opts.overlap_days,
            "max_articles": opts.max_articles,
        }
        live_options = {"max_pages": opts.max_pages} if opts.max_pages else {}
        soccernews = process.create_crawler("soccernews")
        goal = process.create_crawler("goal")
        soccernews_inputs = {}
        if not opts.live_soccernews:
            soccernews_inputs = {"listing": opts.soccernews_listing, "articles": opts.soccernews_articles}
        goal_inputs = {"live": "1"} if opts.live_goal else {
            "listing": opts.goal_listing, "articles": opts.goal_articles,
        }
        process.crawl(soccernews, config=opts.soccernews_config, **soccernews_inputs, **options,
                      **(live_options if opts.live_soccernews else {}))
        process.crawl(goal, config=opts.goal_config, **goal_inputs, **options,
                      **(live_options if opts.live_goal else {}))
        process.start()

        if process.bootstrap_failed:
            self.exitcode = 1
        for crawler in (soccernews, goal):
            stats = crawler.stats.get_stats() if crawler.stats is not None else {}
            status = stats.get("mysql/checkpoint_status")
            if status == "success":
                logger.info(
                    "%s refresh complete (%d inserted)",
                    crawler.spidercls.name,
                    stats.get("mysql/articles_inserted", 0),
                )
            else:
                self.exitcode = 1
                reason = stats.get("finish_reason")
                detail = reason if reason and reason != "finished" else status or "checkpoint unavailable"
                logger.error("%s refresh incomplete (%s)", crawler.spidercls.name, detail)
