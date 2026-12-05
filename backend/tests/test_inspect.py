import math
import unittest

from sportsfinder.indexing.inspect import index_stats, term_info
from sportsfinder.retrieval.tfidf import TfidfRetriever
from tests.test_tfidf import DOCS


class InspectTest(unittest.TestCase):
    def setUp(self):
        self.index = TfidfRetriever.build(DOCS)

    def test_df_counts_documents_containing_the_stem(self):
        info = term_info(self.index, "Liverpool's")
        self.assertEqual(info.term, "liverpool")
        self.assertEqual(info.df, 3)
        self.assertEqual(sorted(p.article_id for p in info.postings), [10, 11, 13])

    def test_idf_is_smoothed_formula(self):
        info = term_info(self.index, "arsenal")  # df = 2 of N = 5
        self.assertAlmostEqual(info.idf, math.log((1 + 5) / (1 + 2)) + 1, places=5)

    def test_postings_sorted_by_weight_and_limited(self):
        postings = term_info(self.index, "liverpool", limit=2).postings
        self.assertEqual(len(postings), 2)
        self.assertGreaterEqual(postings[0].weight, postings[1].weight)

    def test_unknown_and_invalid_words(self):
        self.assertEqual(term_info(self.index, "basketball").df, 0)
        self.assertIsNone(term_info(self.index, "the"))  # a stopword is not indexed
        self.assertIsNone(term_info(self.index, "salah arsenal"))

    def test_stats(self):
        stats = index_stats(self.index, top=1)
        self.assertEqual(stats["documents"], 5)
        self.assertEqual(stats["most_common_terms"], [("liverpool", 3)])
        self.assertEqual(stats["postings"], sum(len(set(self.index.analyzer(t))) for _, t in DOCS))
        self.assertAlmostEqual(stats["avg_doc_length"], sum(len(self.index.analyzer(t)) for _, t in DOCS) / 5)


if __name__ == "__main__":
    unittest.main()
