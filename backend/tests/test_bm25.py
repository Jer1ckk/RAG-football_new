import math
import tempfile
import unittest
from pathlib import Path

from sportsfinder.indexing.preprocess import Analyzer
from sportsfinder.retrieval.bm25 import Bm25Retriever
from tests.test_tfidf import DOCS


def hand_bm25(query, docs, k1=1.5, b=0.75):
    """BM25 as Lucene computes it, written out directly.

    Lucene (and bm25s method="lucene") drops the constant (k1 + 1) from the textbook numerator;
    every score shrinks by the same factor, so rankings are unchanged.
    """
    analyzer = Analyzer()
    tokenized = {doc_id: analyzer(text) for doc_id, text in docs}
    n = len(tokenized)
    avgdl = sum(len(t) for t in tokenized.values()) / n
    scores = {}
    for doc_id, terms in tokenized.items():
        score = 0.0
        for term in analyzer(query):
            df = sum(term in t for t in tokenized.values())
            tf = terms.count(term)
            if df == 0 or tf == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            score += idf * tf / (tf + k1 * (1 - b + b * len(terms) / avgdl))
        scores[doc_id] = score
    return scores


class Bm25Test(unittest.TestCase):
    def setUp(self):
        self.retriever = Bm25Retriever.build(DOCS)

    def test_scores_match_formula(self):
        for query in ["salah injury", "liverpool arsenal", "striker"]:
            expected = hand_bm25(query, DOCS)
            for hit in self.retriever.search(query, k=5):
                self.assertAlmostEqual(hit.score, expected[hit.article_id], places=4, msg=query)

    def test_ranking(self):
        self.assertEqual([h.article_id for h in self.retriever.search("salah injury")], [10, 13])

    def test_unknown_terms_return_nothing(self):
        self.assertEqual(self.retriever.search("basketball"), [])
        self.assertEqual(self.retriever.search(""), [])

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = self.retriever.save(Path(temp))
            self.assertEqual((manifest["count"], manifest["k1"], manifest["b"]), (5, 1.5, 0.75))
            loaded = Bm25Retriever.load(Path(temp))
            self.assertEqual(loaded.search("liverpool win"), self.retriever.search("liverpool win"))


if __name__ == "__main__":
    unittest.main()


class TextbookEquivalenceTest(unittest.TestCase):
    def test_textbook_formula_only_rescales(self):
        k1 = 1.5
        for hit in Bm25Retriever.build(DOCS).search("liverpool salah", k=5):
            textbook = hand_bm25("liverpool salah", DOCS)[hit.article_id] * (k1 + 1)
            self.assertAlmostEqual(hit.score * (k1 + 1), textbook, places=4)
