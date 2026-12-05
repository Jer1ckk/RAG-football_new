import unittest
from datetime import datetime

from sportsfinder.retrieval.base import Hit
from sportsfinder.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from sportsfinder.retrieval.recency import RecencyRetriever, decay


class Fixed:
    def __init__(self, name, ids, scores=None):
        self.name = name
        self.ids = ids
        self.scores = scores or [1.0] * len(ids)

    def search(self, query, k=10):
        return [Hit(i, s, r) for r, (i, s) in enumerate(zip(self.ids[:k], self.scores[:k]), 1)]


class HybridTest(unittest.TestCase):
    def test_rrf_by_hand(self):
        bm25 = Fixed("bm25", [1, 2, 3]).search("")
        vector = Fixed("vector", [3, 1, 4]).search("")
        fused = dict(reciprocal_rank_fusion([bm25, vector], k=60))
        self.assertAlmostEqual(fused[1], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(fused[3], 1 / 63 + 1 / 61)
        self.assertAlmostEqual(fused[2], 1 / 62)
        self.assertAlmostEqual(fused[4], 1 / 63)

    def test_hybrid_order_and_ranks(self):
        hybrid = HybridRetriever([Fixed("a", [1, 2, 3]), Fixed("b", [3, 1, 4])])
        hits = hybrid.search("q", k=3)
        self.assertEqual([h.article_id for h in hits], [1, 3, 2])  # in both lists beats one list
        self.assertEqual([h.rank for h in hits], [1, 2, 3])

    def test_document_in_one_list_only_still_found(self):
        hits = HybridRetriever([Fixed("a", [1]), Fixed("b", [])]).search("q")
        self.assertEqual([h.article_id for h in hits], [1])


class RecencyTest(unittest.TestCase):
    NOW = datetime(2026, 12, 5)

    def test_decay(self):
        self.assertAlmostEqual(decay(0, 30, 0.3), 1.0)
        self.assertAlmostEqual(decay(30, 30, 0.3), 0.3 + 0.7 * 0.5)
        self.assertAlmostEqual(decay(10_000, 30, 0.3), 0.3, places=6)
        self.assertAlmostEqual(decay(-5, 30, 0.3), 1.0)  # future dates are not boosted further

    def test_newer_article_overtakes_slightly_better_older_one(self):
        dates = {1: datetime(2025, 12, 5), 2: datetime(2026, 12, 4), 3: None}
        inner = Fixed("bm25", [1, 2, 3], [10.0, 9.0, 8.0])
        hits = RecencyRetriever(inner, lambda ids: {i: dates[i] for i in ids}, now=lambda: self.NOW).search("q")
        self.assertEqual([h.article_id for h in hits], [2, 1, 3])
        self.assertTrue(RecencyRetriever(inner, lambda ids: {}).name.endswith("+recency"))


if __name__ == "__main__":
    unittest.main()
