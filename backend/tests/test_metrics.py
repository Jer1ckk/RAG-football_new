import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, for the evaluation package

from evaluation.agreement import cohen_kappa  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    average_precision, mean, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank,
)

# Worked example (Manning, Raghavan & Schütze style): 10 results, relevant at ranks 1, 3, 6, 10;
# 5 relevant documents exist in total (one was never retrieved).
RANKING = list(range(1, 11))
QRELS = {1: 1, 3: 1, 6: 1, 10: 1, 99: 1, 2: 0}


class MetricsTest(unittest.TestCase):
    def test_precision(self):
        self.assertAlmostEqual(precision_at_k(RANKING, QRELS, 5), 2 / 5)
        self.assertAlmostEqual(precision_at_k(RANKING, QRELS, 10), 4 / 10)
        self.assertAlmostEqual(precision_at_k([1], QRELS, 5), 1 / 5)  # short list: missing = not relevant

    def test_recall(self):
        self.assertAlmostEqual(recall_at_k(RANKING, QRELS, 5), 2 / 5)
        self.assertAlmostEqual(recall_at_k(RANKING, QRELS, 10), 4 / 5)

    def test_average_precision(self):
        expected = (1 / 1 + 2 / 3 + 3 / 6 + 4 / 10) / 5  # unretrieved relevant doc contributes 0
        self.assertAlmostEqual(average_precision(RANKING, QRELS), expected)
        self.assertAlmostEqual(average_precision(RANKING, QRELS, k=3), (1 + 2 / 3) / 5)

    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank([5, 3, 1], QRELS), 1 / 2)
        self.assertEqual(reciprocal_rank([2, 4], QRELS), 0.0)

    def test_ndcg_graded(self):
        qrels = {1: 2, 2: 1, 3: 0, 4: 2}
        ranking = [1, 2, 3, 4]
        dcg = 3 / math.log2(2) + 1 / math.log2(3) + 0 + 3 / math.log2(5)
        ideal = 3 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(ndcg_at_k(ranking, qrels, 4), dcg / ideal)
        self.assertAlmostEqual(ndcg_at_k([1, 4, 2], qrels, 3), 1.0)

    def test_no_relevant_documents(self):
        self.assertEqual(ndcg_at_k([1, 2], {1: 0}, 2), 0.0)
        self.assertEqual(recall_at_k([1], {}, 1), 0.0)
        self.assertEqual(average_precision([1], {}), 0.0)

    def test_mean(self):
        self.assertEqual(mean([0.5, 1.0]), 0.75)
        self.assertEqual(mean([]), 0.0)


class KappaTest(unittest.TestCase):
    def test_perfect_and_chance(self):
        self.assertEqual(cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]), 1.0)
        # Textbook example: 50 items, observed 0.7, expected 0.5 -> kappa 0.4
        a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
        b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
        self.assertAlmostEqual(cohen_kappa(a, b), 0.4)


if __name__ == "__main__":
    unittest.main()
