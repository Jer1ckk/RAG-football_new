import tempfile
import unittest
from pathlib import Path

from sportsfinder.retrieval.tfidf import TfidfRetriever

DOCS = [
    (10, "Salah injured hamstring Liverpool"),
    (11, "Liverpool beat Arsenal at Anfield"),
    (12, "Arsenal sign new striker"),
    (13, "Salah scores twice as Liverpool win"),
    (14, "Chelsea manager sacked"),
]


class TfidfTest(unittest.TestCase):
    def setUp(self):
        self.retriever = TfidfRetriever.build(DOCS)

    def test_ranking(self):
        hits = self.retriever.search("salah injury", k=5)
        # Both docs match only "salah": the stemmer maps "injury" to "injuri" but "injured" to "injur".
        # Doc 10 ranks first because it is shorter, so "salah" carries more of its weight.
        self.assertEqual([h.article_id for h in hits], [10, 13])
        self.assertEqual([h.rank for h in hits], [1, 2])
        self.assertGreater(hits[0].score, hits[1].score)

    def test_scores_are_cosine(self):
        for hit in self.retriever.search("liverpool", k=5):
            self.assertTrue(0 < hit.score <= 1.0001)

    def test_unknown_terms_return_nothing(self):
        self.assertEqual(self.retriever.search("basketball"), [])
        self.assertEqual(self.retriever.search("the"), [])

    def test_k_limits_results(self):
        self.assertEqual(len(self.retriever.search("liverpool arsenal salah", k=2)), 2)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = self.retriever.save(Path(temp))
            self.assertEqual(manifest["count"], 5)
            self.assertEqual(manifest["max_article_id"], 14)
            loaded = TfidfRetriever.load(Path(temp))
            self.assertEqual(loaded.search("salah injury"), self.retriever.search("salah injury"))


if __name__ == "__main__":
    unittest.main()
