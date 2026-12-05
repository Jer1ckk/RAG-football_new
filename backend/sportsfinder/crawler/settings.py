import os

BOT_NAME = "sports_crawler"
SPIDER_MODULES = ["sportsfinder.crawler.spiders"]
COMMANDS_MODULE = "sportsfinder.crawler.commands"

contact_email = os.environ.get("SPORTSFINDER_CONTACT_EMAIL") or "contact@example.invalid"
USER_AGENT = f"SportsFinderBot/0.1 (academic information retrieval; contact: {contact_email})"
ROBOTSTXT_OBEY = True
ROBOTSTXT_USER_AGENT = "SportsFinderBot"

CONCURRENT_REQUESTS = 4
DOWNLOAD_DELAY = 2
AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 2
AUTOTHROTTLE_MAX_DELAY = 10

FEED_EXPORT_ENCODING = "utf-8"
FEED_EXPORT_FIELDS = [
    "id", "title", "description", "content", "date", "source", "url", "category"
]

REQUEST_FINGERPRINTER_CLASS = "sportsfinder.crawler.urls.CrawlRequestFingerprinter"
DOWNLOADER_MIDDLEWARES = {
    "sportsfinder.crawler.middlewares.AllowedDomainMiddleware": 75,
    "sportsfinder.crawler.middlewares.BatchPauseMiddleware": 150,
}
TELNETCONSOLE_ENABLED = False
REMOTE_CONTROL_ENABLED = False
