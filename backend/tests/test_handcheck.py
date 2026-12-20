import csv
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from sportsfinder.api.app import GRADE_COLUMN, create_app
from tests.test_api import fake_engine

FIELDS = ["query_id", "article_id", "query", "information_need", "title", "opening_text", GRADE_COLUMN]


class HandcheckTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.eval_dir = Path(temp.name)
        (self.eval_dir / "results").mkdir()
        (self.eval_dir / "data").mkdir()
        self.csv = self.eval_dir / "data" / "handcheck.csv"
        with self.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for i, article in enumerate((10, 11, 12)):
                writer.writerow({"query_id": "q01", "article_id": article, "query": "salah injury",
                                 "information_need": "Salah injury news", "title": f"T{i}",
                                 "opening_text": "text", GRADE_COLUMN: ""})
        (self.eval_dir / "data" / "qrels.jsonl").write_text("".join(
            json.dumps({"query_id": "q01", "article_id": a, "grade": g}) + "\n" for a, g in ((10, 2), (11, 0), (12, 1))))

        def engine():
            e = fake_engine(self.eval_dir / "results")
            return e

        context = TestClient(create_app(engine))
        self.client = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def test_rows_are_blind(self):
        rows = self.client.get("/api/handcheck").json()["rows"]
        self.assertEqual(len(rows), 3)
        self.assertNotIn("claude", json.dumps(rows).lower())
        self.assertIsNone(rows[0]["grade"])

    def test_grading_saves_to_csv_and_agreement_waits_until_done(self):
        self.assertEqual(self.client.put("/api/handcheck/0", json={"grade": 2}).json()["graded"], 1)
        self.assertEqual(self.client.get("/api/handcheck/agreement").status_code, 409)
        self.client.put("/api/handcheck/1", json={"grade": 1})
        self.client.put("/api/handcheck/2", json={"grade": 1})
        with self.csv.open(encoding="utf-8") as f:
            self.assertEqual([r[GRADE_COLUMN] for r in csv.DictReader(f)], ["2", "1", "1"])
        result = self.client.get("/api/handcheck/agreement").json()
        self.assertEqual(result["graded"], 3)
        self.assertAlmostEqual(result["exact"], 2 / 3)
        self.assertEqual([d["article_id"] for d in result["disagreements"]], [11])
        self.assertTrue((self.eval_dir / "results" / "grading" / "agreement.txt").exists())

    def test_clear_and_validation(self):
        self.client.put("/api/handcheck/0", json={"grade": 2})
        self.assertEqual(self.client.put("/api/handcheck/0", json={"grade": None}).json()["graded"], 0)
        self.assertEqual(self.client.put("/api/handcheck/0", json={"grade": 3}).status_code, 422)
        self.assertEqual(self.client.put("/api/handcheck/9", json={"grade": 1}).status_code, 404)


if __name__ == "__main__":
    unittest.main()
