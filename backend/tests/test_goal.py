import unittest

from scrapy.http import HtmlResponse

from sportsfinder.crawler.spiders.goal import GoalSpider


ORIGIN = "https://www.goal.com"
HOME = f"{ORIGIN}/en-sg"
NEWS = f"{HOME}/news"


class GoalDiscoveryTests(unittest.TestCase):
    def test_article_body_supports_plain_paragraphs_in_goal_body_containers(self):
        spider = GoalSpider(storage="feed")
        spider.load_config()
        url = f"{NEWS}/story/blt123"
        for body_class in ("fco-article-body", "fco-json-rte-article-body"):
            with self.subTest(body_class=body_class):
                response = HtmlResponse(url, encoding="utf-8", body=f"""
                    <article class="component-article">
                      <h1>Match report</h1>
                      <p class="fco-article-teaser">Teaser outside the article body.</p>
                      <div class="{body_class}">
                        <p>First <strong>paragraph</strong>.</p>
                        <div><p>Related match details.</p></div>
                        <p>Second paragraph.</p>
                      </div>
                    </article>
                """)
                record = spider.parse_record(response, url)
                self.assertIsNotNone(record)
                self.assertEqual(record["content"], "First paragraph.\n\nSecond paragraph.")

    def test_live_crawl_can_start_at_a_numbered_news_page(self):
        spider = GoalSpider(live="1", start_page="76", storage="feed")
        robots = HtmlResponse(spider.robots_url, body="", encoding="utf-8")
        self.assertEqual([request.url for request in spider.parse_robots(robots)], [f"{NEWS}/76"])

    def test_live_crawl_follows_news_and_list_articles_from_the_news_archive(self):
        spider = GoalSpider(live="1", storage="feed")
        spider.load_config()

        def requests(url: str, html: str) -> list:
            return list(spider.parse(HtmlResponse(url, body=html, encoding="utf-8")))

        seed = HtmlResponse(spider.robots_url, body="", encoding="utf-8")
        self.assertEqual([request.url for request in spider.parse_robots(seed)], [HOME])
        home_requests = requests(HOME, """
            <a href="https://offsite.invalid/en-sg/news">Off-site news</a>
            <a href="/en-sg/transfers">Transfers</a>
            <a href="/en-sg/news/example/blt123">Headline</a>
            <a href="/en-sg/news">Breaking News</a>
        """)
        self.assertEqual([request.url for request in home_requests], [NEWS])

        archive_requests = requests(f"{NEWS}/2", """
            <div class="component-news-archive">
              <div data-testid="article-card">
                <a data-testid="card-title-url" href="/en-sg/news/story/blt123">News</a>
                <a data-testid="card-title-url" href="/en-sg/lists/story/blt234">List</a>
                <a data-testid="card-title-url" href="/en-sg/originals/story/blt456">Originals</a>
                <a data-testid="card-title-url" href="/en/news/story/blt789">Other locale</a>
              </div>
              <div class="component-paginator">
                <a href="/en-sg/news">Newer</a>
                <a href="/en-sg/news/3">Older</a>
              </div>
            </div>
        """)
        self.assertEqual(
            [(request.url, request.callback) for request in archive_requests],
            [
                (f"{NEWS}/story/blt123", spider.parse_article),
                (f"{HOME}/lists/story/blt234", spider.parse_article),
                (f"{NEWS}/3", spider.parse),
            ],
        )
