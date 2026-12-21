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


class EchoLLM:
    name = "fake/echo"

    def complete(self, messages):
        self.prompt = messages[1].content
        return "Salah was injured [1], see also [9]."

    def stream(self, messages):
        yield from ["Salah was ", "injured [1]", ", see also [9]."]


def fake_engine(results_dir: Path, llm_factory=EchoLLM) -> SearchEngine:
    tfidf = TfidfRetriever.build(DOCS)
    return SearchEngine(
        llm_factory=llm_factory,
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
        (self.dir / "search").mkdir()
        (self.dir / "search" / "results.csv").write_text("method,nDCG@10\nbm25,0.68\n", encoding="utf-8")
        self.assertEqual(self.client.get("/api/eval/results").json()["results"], [{"method": "bm25", "nDCG@10": 0.68}])


class AskTest(unittest.TestCase):
    def client_for(self, llm_factory):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cm = TestClient(create_app(lambda: fake_engine(Path(temp.name), llm_factory)))
        self.addCleanup(cm.__exit__, None, None, None)
        return cm.__enter__()

    def test_ask_returns_cited_answer_and_results(self):
        client = self.client_for(EchoLLM)
        body = client.post("/api/ask", json={"q": "salah injury", "method": "bm25"}).json()
        self.assertEqual(body["answer"], "Salah was injured [1], see also.")
        self.assertEqual(body["cited"], [1])
        self.assertEqual(body["sources"], [1])  # result 2 repeats result 1's title, so it is skipped
        self.assertEqual(body["model"], "fake/echo")
        self.assertEqual([r["article_id"] for r in body["results"]], [10])  # only what the LLM read

    def test_ask_without_model_still_returns_results(self):
        from sportsfinder.rag.providers import LLMError

        def broken():
            raise LLMError("could not reach http://localhost:11434")

        body = self.client_for(broken).post("/api/ask", json={"q": "salah injury", "method": "bm25"}).json()
        self.assertIsNone(body["answer"])
        self.assertIn("could not reach", body["error"])
        self.assertEqual([r["article_id"] for r in body["results"]], [10])

    def stream_events(self, llm_factory):
        import json

        response = self.client_for(llm_factory).post("/api/ask/stream", json={"q": "salah injury", "method": "bm25"})
        self.assertEqual(response.status_code, 200)
        return [json.loads(line) for line in response.text.splitlines()]

    def test_stream_sends_results_then_text_then_checked_answer(self):
        events = self.stream_events(EchoLLM)
        self.assertEqual([e["type"] for e in events], ["results", "token", "token", "token", "done", "fresh"])
        self.assertEqual([r["article_id"] for r in events[0]["results"]], [10])
        self.assertEqual("".join(e["text"] for e in events[1:4]), "Salah was injured [1], see also [9].")
        self.assertEqual(events[4]["answer"], "Salah was injured [1], see also.")  # the bad citation is removed
        self.assertEqual(events[4]["cited"], [1])
        self.assertTrue(events[4]["answered"])

    def test_refusal_is_marked_not_answered(self):
        from sportsfinder.rag.answer import NO_ANSWER

        class Refuses(EchoLLM):
            def complete(self, messages):
                return NO_ANSWER

            def stream(self, messages):
                yield NO_ANSWER

        body = self.client_for(Refuses).post("/api/ask", json={"q": "salah injury", "method": "bm25"}).json()
        self.assertEqual((body["answer"], body["answered"], body["cited"]), (NO_ANSWER, False, []))
        done = next(e for e in self.stream_events(Refuses) if e["type"] == "done")
        self.assertFalse(done["answered"])

    def test_stream_reports_model_failures(self):
        from sportsfinder.rag.providers import LLMError

        class Breaks(EchoLLM):
            def stream(self, messages):
                yield "Salah"
                raise LLMError("model stopped")

        def missing():
            raise LLMError("not configured")

        for factory, message in ((Breaks, "model stopped"), (missing, "not configured")):
            done = next(e for e in self.stream_events(factory) if e["type"] == "done")
            self.assertIsNone(done["answer"])
            self.assertEqual(done["error"], message)

    def test_stream_validation(self):
        client = self.client_for(EchoLLM)
        self.assertEqual(client.post("/api/ask/stream", json={"q": "x", "method": "nope"}).status_code, 400)

    def test_ask_validation(self):
        client = self.client_for(EchoLLM)
        self.assertEqual(client.post("/api/ask", json={"q": ""}).status_code, 422)
        self.assertEqual(client.post("/api/ask", json={"q": "x", "method": "nope"}).status_code, 400)


class ReloadTest(unittest.TestCase):
    def test_engine_reloads_when_index_version_changes(self):
        import time as time_module
        from sportsfinder.api import app as app_module

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        disk = {"version": 1}
        built = []

        def factory():
            engine = fake_engine(Path(temp.name))
            engine.version = lambda: disk["version"]
            engine.loaded_version = disk["version"]
            built.append(engine)
            return engine

        original = app_module.RELOAD_CHECK_SECONDS
        app_module.RELOAD_CHECK_SECONDS = 0
        self.addCleanup(setattr, app_module, "RELOAD_CHECK_SECONDS", original)
        with TestClient(create_app(factory)) as client:
            client.get("/api/search", params={"q": "salah", "method": "bm25"})
            self.assertEqual(len(built), 1)
            disk["version"] = 2  # an update swapped new index files in
            self.assertEqual(client.get("/api/search", params={"q": "salah", "method": "bm25"}).status_code, 200)
            for _ in range(50):
                if len(built) == 2:
                    break
                time_module.sleep(0.02)
            self.assertEqual(len(built), 2)


class FuseTest(unittest.TestCase):
    def test_fuse_rankings(self):
        from sportsfinder.api.app import fuse_rankings

        a = [{"article_id": 1, "rank": 1}, {"article_id": 2, "rank": 2}]
        b = [{"article_id": 3, "rank": 1}, {"article_id": 2, "rank": 2}]
        fused = fuse_rankings([a, b])
        self.assertEqual([r["article_id"] for r in fused], [2, 1, 3])  # in both lists beats top of one
        self.assertEqual([r["rank"] for r in fused], [1, 2, 3])


class SnippetTest(unittest.TestCase):
    def test_snippet(self):
        self.assertEqual(snippet("a b c", 5), "a b c")
        self.assertEqual(snippet("a b c d", 2), "a b …")


if __name__ == "__main__":
    unittest.main()
