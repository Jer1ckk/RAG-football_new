import unittest

from sportsfinder.retrieval.base import Hit
from sportsfinder.retrieval.rerank import RerankRetriever


class Fixed:
    name = "fixed"

    def search(self, query, k=10):
        return [Hit(a, 1 / a, a) for a in range(1, 6)][:k]


def build(texts, depth=5):
    scorer = lambda query, passages: [float(len(p)) for p in passages]  # longer passage = better
    return RerankRetriever(Fixed(), lambda q, ids: {i: texts[i] for i in ids if i in texts}, scorer, depth)


class RerankTest(unittest.TestCase):
    def test_orders_by_scorer_and_renumbers(self):
        hits = build({1: "a", 2: "aaa", 3: "aa", 4: "aaaa", 5: "aaaaa"}).search("q", 3)
        self.assertEqual([h.article_id for h in hits], [5, 4, 2])
        self.assertEqual([h.rank for h in hits], [1, 2, 3])

    def test_only_the_top_depth_is_reranked(self):
        hits = build({i: "a" * i for i in range(1, 6)}, depth=2).search("q", 5)
        self.assertEqual([h.article_id for h in hits], [2, 1, 3, 4, 5])

    def test_missing_passages_keep_first_stage_order_at_the_end(self):
        hits = build({3: "aa", 5: "a"}).search("q", 5)
        self.assertEqual([h.article_id for h in hits], [3, 5, 1, 2, 4])
        self.assertEqual([h.article_id for h in build({}).search("q", 5)], [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
