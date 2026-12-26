"""Hosted mode: TiDB retrievers and sync, the OpenAI-compatible LLM, DB TLS, and public-site protections."""

import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from sportsfinder import config
from sportsfinder.api.app import create_app
from sportsfinder.api.limits import AnswerCache, AskLimiter, LimitReached, client_ip
from sportsfinder.indexing.corpus import Article
from sportsfinder.indexing.tidb_sync import sync
from sportsfinder.rag import providers
from sportsfinder.rag.providers import LLMError, OpenAICompatLLM, llm_from_env
from sportsfinder.retrieval.tidb import (TidbBM25Retriever, TidbVectorRetriever, best_per_article, corpus_stats,
                                         vector_literal)
from tests.test_api import EchoLLM, fake_engine


class FakeDb:
    """Stands in for retrieval.tidb.Connections: records SQL and returns canned rows."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def query(self, sql, params=()):
        self.calls.append((sql, list(params)))
        return self.results.pop(0)


class FakeEmbedder:
    name = "fake"

    def embed_query(self, text):
        return np.array([1.0, 0.0])

    def embed_documents(self, texts):
        return np.array([[float(len(t)), 0.5] for t in texts])


class TidbRetrieverTest(unittest.TestCase):
    def test_best_passage_per_article(self):
        hits = best_per_article([(7, 0.4), (3, 0.9), (7, 0.95), (3, 0.1), (5, 0.9)], k=2)
        self.assertEqual([(h.article_id, h.score, h.rank) for h in hits], [(7, 0.95, 1), (3, 0.9, 2)])

    def test_vector_literal(self):
        self.assertEqual(vector_literal(np.array([0.5, -1.0])), "[0.500000,-1.000000]")

    def test_bm25_uses_full_text_search(self):
        db = FakeDb([(10, 3.2), (11, 2.0), (10, 1.0)])
        hits = TidbBM25Retriever(db).search("salah injury", 2)
        self.assertEqual([h.article_id for h in hits], [10, 11])
        sql, params = db.calls[0]
        self.assertIn("FTS_MATCH_WORD(%s, text)", sql)
        self.assertEqual(params, ["salah injury", "salah injury", 10])  # 5 passages per wanted article
        self.assertEqual(TidbBM25Retriever(FakeDb()).search("  ", 5), [])

    def test_vector_search_and_best_passages(self):
        db = FakeDb([(10, 0.8), (12, 0.7)], [(12, "near"), (10, "best of 10"), (12, "far")])
        retriever = TidbVectorRetriever(db, FakeEmbedder())
        self.assertEqual([h.article_id for h in retriever.search("q", 5)], [10, 12])
        self.assertIn("VEC_COSINE_DISTANCE(embedding, %s)", db.calls[0][0])
        self.assertEqual(db.calls[0][1][0], "[1.000000,0.000000]")
        self.assertEqual(retriever.best_passages("q", [10, 12]), {12: "near", 10: "best of 10"})
        self.assertEqual(db.calls[1][1][:2], [10, 12])

    def test_corpus_stats(self):
        db = FakeDb([(51388, datetime(2026, 12, 19, 8, 0))], [(142049, 51300)])
        stats = corpus_stats(db)
        self.assertEqual(stats["articles"], 51388)
        self.assertEqual(stats["vector"]["chunks"], 142049)
        self.assertEqual(stats["vector"]["built_at"], "2026-12-19T08:00:00+00:00")


class TidbSyncTest(unittest.TestCase):
    def test_inserts_every_passage_with_its_embedding(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        articles = [Article(1, "Title", "word " * 300, None, "GOAL", "u1"), Article(2, "Short", "tiny", None, "GOAL", "u2")]
        self.assertEqual(sync(connection, FakeEmbedder(), batch=2, articles=articles), 2)
        rows = [row for call in cursor.executemany.call_args_list for row in call.args[1]]
        self.assertEqual([(r[0], r[1]) for r in rows], [(1, 0), (1, 1), (2, 0)])
        self.assertTrue(rows[0][3].startswith("[") and rows[0][3].endswith(",0.500000]"))
        self.assertIn("INSERT IGNORE", cursor.executemany.call_args.args[0])


class OpenAICompatTest(unittest.TestCase):
    def test_env_selection(self):
        env = {"LLM_PROVIDER": "openai", "LLM_BASE_URL": "https://api.example/v1/", "LLM_API_KEY": "k",
               "LLM_MODEL": "qwen/qwen3.8-27b", "LLM_REASONING_EFFORT": "none"}
        with patch.object(providers, "load_dotenv"), patch.dict("os.environ", env, clear=True):
            llm = llm_from_env()
        self.assertIsInstance(llm, OpenAICompatLLM)
        self.assertEqual((llm.name, llm.url, llm.reasoning_effort), ("openai/qwen/qwen3.8-27b", "https://api.example/v1", "none"))
        with patch.object(providers, "load_dotenv"), patch.dict("os.environ", {"LLM_PROVIDER": "openai"}, clear=True):
            with self.assertRaisesRegex(LLMError, "LLM_API_KEY"):
                llm_from_env()

    def test_complete_sends_key_and_strips_thinking(self):
        reply = {"choices": [{"message": {"content": "<think>hm</think> Salah is out [1]."}}]}
        with patch.object(providers, "_post", return_value=reply) as post:
            text = OpenAICompatLLM("m", "https://api.example/v1", "secret", "none").complete([providers.Message("user", "q")])
        self.assertEqual(text, "Salah is out [1].")
        url, payload = post.call_args.args
        self.assertEqual(url, "https://api.example/v1/chat/completions")
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer secret"})

    def test_stream_reads_server_sent_events(self):
        lines = ['data: {"choices":[{"delta":{"role":"assistant"}}]}', "",
                 'data: {"choices":[{"delta":{"content":"Salah "}}]}',
                 'data: {"choices":[{"delta":{"content":"is out [1]."}}]}', "data: [DONE]"]
        response = MagicMock(status_code=200)
        response.iter_lines.return_value = iter(lines)
        with patch.object(providers.httpx, "stream") as stream:
            stream.return_value.__enter__.return_value = response
            pieces = list(OpenAICompatLLM("m", "https://api.example/v1", "k").stream([providers.Message("user", "q")]))
        self.assertEqual(pieces, ["Salah ", "is out [1]."])
        self.assertNotIn("reasoning_effort", stream.call_args.kwargs["json"])

    def test_stream_rate_limit(self):
        with patch.object(providers.httpx, "stream") as stream:
            stream.return_value.__enter__.return_value = MagicMock(status_code=429)
            with self.assertRaisesRegex(LLMError, "rate limit"):
                list(OpenAICompatLLM("m", "https://x", "k").stream([providers.Message("user", "q")]))


class DatabaseTlsTest(unittest.TestCase):
    def test_ssl_only_when_enabled(self):
        with patch.object(config, "load_dotenv"), patch.dict("os.environ", {}, clear=True):
            self.assertEqual(config.ssl_options(), {})
        with patch.object(config, "load_dotenv"), patch.dict("os.environ", {"DB_SSL": "on"}, clear=True):
            self.assertTrue(Path(config.ssl_options()["ssl"]["ca"]).exists())


class LimitsTest(unittest.TestCase):
    def test_per_minute_per_day_and_site_limits(self):
        now = [datetime(2026, 12, 26, 10).timestamp()]
        limiter = AskLimiter(per_minute=2, per_day=3, site_per_day=4, clock=lambda: now[0])
        limiter.check("a")
        limiter.check("a")
        with self.assertRaisesRegex(LimitReached, "Try again in"):
            limiter.check("a")
        now[0] += 61
        limiter.check("a")
        with self.assertRaisesRegex(LimitReached, "daily limit"):
            limiter.check("a")
        limiter.check("b")
        with self.assertRaisesRegex(LimitReached, "resting until tomorrow"):
            limiter.check("c")
        now[0] += 24 * 3600  # the next UTC day starts over
        limiter.check("a")

    def test_cache_expires(self):
        now = [0.0]
        cache = AnswerCache(minutes=1, clock=lambda: now[0])
        key = AnswerCache.key("How old is  Ronaldo?", "hybrid", False)
        self.assertEqual(key, AnswerCache.key("how old is ronaldo", "hybrid", False))
        cache.put(key, "answer")
        self.assertEqual(cache.get(key), "answer")
        now[0] += 61
        self.assertIsNone(cache.get(key))

    def test_client_ip(self):
        self.assertEqual(client_ip({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}, "10.0.0.9"), "1.2.3.4")
        self.assertEqual(client_ip({}, "10.0.0.9"), "10.0.0.9")


class PublicSiteTest(unittest.TestCase):
    def client(self, **protections):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.calls = 0
        test = self

        class CountingLLM(EchoLLM):
            def stream(self, messages):
                test.calls += 1
                yield from super().stream(messages)

            def complete(self, messages):
                test.calls += 1
                return super().complete(messages)

        cm = TestClient(create_app(lambda: fake_engine(Path(temp.name), CountingLLM), **protections))
        self.addCleanup(cm.__exit__, None, None, None)
        return cm.__enter__()

    def test_handcheck_edits_blocked(self):
        response = self.client(public=True).put("/api/handcheck/0", json={"grade": 1})
        self.assertEqual(response.status_code, 403)

    def test_ask_limit(self):
        client = self.client(limiter=AskLimiter(per_minute=1))
        self.assertEqual(client.post("/api/ask", json={"q": "salah injury", "method": "bm25"}).status_code, 200)
        response = client.post("/api/ask/stream", json={"q": "liverpool", "method": "bm25"})
        self.assertEqual(response.status_code, 429)
        self.assertIn("Try again", response.json()["detail"])

    def test_repeated_question_uses_cache_not_model_or_quota(self):
        client = self.client(limiter=AskLimiter(per_minute=1), cache=AnswerCache(minutes=10))
        first = [json.loads(l) for l in client.post("/api/ask/stream", json={"q": "Salah injury", "method": "bm25"}).text.splitlines()]
        again = client.post("/api/ask/stream", json={"q": "salah injury?", "method": "bm25"})
        self.assertEqual(again.status_code, 200)  # not limited: no model call
        events = [json.loads(l) for l in again.text.splitlines()]
        self.assertEqual([e["type"] for e in events], ["results", "token", "done", "fresh"])
        self.assertTrue(events[2]["cached"])
        self.assertEqual(events[2]["answer"], first[4]["answer"])
        self.assertEqual(client.post("/api/ask", json={"q": "salah injury", "method": "bm25"}).json()["cited"], [1])
        self.assertEqual(self.calls, 1)

    def test_fewer_passages(self):
        body = self.client(rag_sources=1).post("/api/ask", json={"q": "liverpool", "method": "bm25"}).json()
        self.assertEqual(len(body["sources"]), 1)

    def test_stats_from_database(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        def engine():
            e = fake_engine(Path(temp.name))
            e.tfidf = None
            e.stats = lambda: {"articles": 5, "vector": {"count": 5, "chunks": 9, "built_at": "2026-12-19T08:00:00+00:00"}}
            return e

        with TestClient(create_app(engine)) as client:
            body = client.get("/api/index/stats").json()
        self.assertEqual(body["articles"], 5)
        self.assertEqual(body["indexes"]["vector"]["chunks"], 9)


if __name__ == "__main__":
    unittest.main()
