import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from sportsfinder.api.app import create_app
from sportsfinder.api.freshness import TopUp
from sportsfinder.indexing.corpus import Article

NOW = datetime.now(timezone.utc).replace(tzinfo=None)
FRESH = Article(500, "Salah returns to training", "Mohamed Salah trained with the squad today after injury.",
                NOW, "GOAL", "https://goal/500")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(crawl_adds=(), clock=None, on_new=None):
    db = {"rows": []}
    calls = []

    def crawl():
        calls.append("crawl")
        db["rows"].extend(crawl_adds)
        return "ok"

    topup = TopUp(crawl=crawl, indexed_max=lambda: 100, load_unindexed=lambda after: [a for a in db["rows"] if a.id > after],
                  on_new=on_new, clock=clock or Clock())
    return topup, calls


class TopUpTest(unittest.TestCase):
    def test_stale_results_trigger_one_check_then_throttle(self):
        clock = Clock()
        topup, calls = make(clock=clock)
        old = [NOW - timedelta(days=3)]
        self.assertTrue(topup.maybe_check(old))
        self.assertFalse(topup.maybe_check(old))  # within 10 minutes
        clock.t = 601
        self.assertTrue(topup.maybe_check(old))
        self.assertEqual(calls, ["crawl", "crawl"])

    def test_recent_results_do_not_trigger(self):
        topup, calls = make()
        self.assertFalse(topup.maybe_check([NOW - timedelta(hours=1)]))
        self.assertEqual(calls, [])

    def test_new_article_is_searchable_and_triggers_index_update(self):
        updates = []
        topup, _ = make(crawl_adds=[FRESH], on_new=lambda: updates.append(1))
        topup.check()
        self.assertEqual(topup.status()["new_articles"], 1)
        self.assertEqual(updates, [1])
        found = topup.search("salah training")
        self.assertEqual([a.id for a, _ in found], [500])
        self.assertEqual(topup.search("salah", exclude={500}), [])
        self.assertEqual(topup.search("arsenal"), [])

    def test_weak_matches_are_left_out(self):
        other = Article(501, "Arsenal defender out", "The defender has an injury.", NOW, "GOAL", "https://goal/501")
        topup, _ = make(crawl_adds=[FRESH, other])
        topup.check()

        def found(query):
            return [a.id for a, _ in topup.search(query)]

        self.assertEqual(found("salah injury"), [500])  # 501 only shares "injury"
        self.assertEqual(found("latest salah news today"), [500])  # generic words are not required
        self.assertEqual(found("salah injury training liverpool"), [500])  # 3 of 4 is enough
        self.assertEqual(found("salah contract liverpool"), [])  # 1 of 3 is not

    def test_only_recent_dated_articles_are_fresh(self):
        def salah(id, published):
            return Article(id, "Salah injury", "Salah has an injury.", published, "GOAL", f"https://goal/{id}")

        topup, _ = make(crawl_adds=[salah(501, NOW - timedelta(hours=47)), salah(502, NOW - timedelta(hours=49)),
                                    salah(503, None)])
        topup.check()
        self.assertEqual([a.id for a, _ in topup.search("salah injury")], [501])


class ApiFreshnessTest(unittest.TestCase):
    def test_search_includes_fresh_matches(self):
        from tests.test_api import fake_engine

        topup, calls = make(crawl_adds=[FRESH])
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        with TestClient(create_app(lambda: fake_engine(Path(temp.name)), topup=topup)) as client:
            body = client.get("/api/search", params={"q": "salah", "method": "bm25"}).json()
        self.assertEqual(calls, ["crawl"])  # the toy results are old, so a check ran
        self.assertTrue(body["freshness"]["checked_now"])
        self.assertEqual([f["article_id"] for f in body["fresh"]], [500])


if __name__ == "__main__":
    unittest.main()
