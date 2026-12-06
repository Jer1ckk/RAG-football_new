import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from sportsfinder.api.app import SearchEngine, create_app, snippet
from sportsfinder.indexing.corpus import Article
from sportsfinder.retrieval.bm25 import Bm25Retriever
from sportsfinder.retrieval.tfidf import TfidfRetriever
from tests.test_tfidf import DOCS

ARTICLES = {
    i: Article(i, text.split(" ", 2)[0] + " headline", text + " " + "word " * 60,
               datetime(2026, 11, i - 9), "GOAL", f"https://example.test/{i}")
    for i, text in DOCS
}


def fake_engine(results_dir: Path) -> SearchEngine:
    tfidf = TfidfRetriever.build(DOCS)
    return SearchEngine(
        retrievers={"tfidf": tfidf, "bm25": Bm25Retriever.build(DOCS)},
        articles=lambda ids: {i: ARTICLES[i] for i in ids if i in ARTICLES},
        tfidf=tfidf,
        index_dir=results_dir,
        results_dir=results_dir,
    )


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.client_cm = TestClient(create_app(lambda: fake_engine(self.dir)))
        self.client = self.client_cm.__enter__()

    def tearDown(self):
        self.client_cm.__exit__(None, None, None)
        self.temp.cleanup()

    def test_search(self):
        body = self.client.get("/api/search", params={"q": "salah injury", "method": "bm25", "k": 5}).json()
        self.assertEqual([r["article_id"] for r in body["results"]], [10, 13])
        first = body["results"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["url"], "https://example.test/10")
        self.assertTrue(first["snippet"].endswith("…"))
        self.assertEqual(first["published_at"], "2026-11-01T00:00:00")

    def test_search_validation(self):
        self.assertEqual(self.client.get("/api/search", params={"q": "x", "method": "nope"}).status_code, 400)
        self.assertEqual(self.client.get("/api/search", params={"q": ""}).status_code, 422)
        self.assertEqual(self.client.get("/api/search", params={"q": "x", "method": "bm25", "k": 0}).status_code, 422)
        self.assertEqual(
            self.client.get("/api/search", params={"q": "x", "method": "bm25", "recency": True}).status_code, 400)

    def test_no_results(self):
        body = self.client.get("/api/search", params={"q": "basketball", "method": "tfidf"}).json()
        self.assertEqual(body["results"], [])

    def test_term(self):
        body = self.client.get("/api/index/term/Liverpool").json()
        self.assertEqual((body["term"], body["df"]), ("liverpool", 3))
        self.assertEqual(len(body["postings"]), 3)
        self.assertEqual(self.client.get("/api/index/term/the").status_code, 400)

    def test_stats(self):
        body = self.client.get("/api/index/stats").json()
        self.assertEqual(body["methods"], ["bm25", "tfidf"])
        self.assertEqual(body["tfidf"]["documents"], 5)

    def test_eval_results(self):
        self.assertEqual(self.client.get("/api/eval/results").status_code, 404)
        (self.dir / "results.csv").write_text("method,nDCG@10\nbm25,0.68\n", encoding="utf-8")
        self.assertEqual(self.client.get("/api/eval/results").json()["results"], [{"method": "bm25", "nDCG@10": 0.68}])


class SnippetTest(unittest.TestCase):
    def test_snippet(self):
        self.assertEqual(snippet("a b c", 5), "a b c")
        self.assertEqual(snippet("a b c d", 2), "a b …")


if __name__ == "__main__":
    unittest.main()
