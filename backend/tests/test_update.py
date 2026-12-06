import json
import tempfile
import unittest
from pathlib import Path

from sportsfinder.indexing.update import swap_in, update


def write_manifest(directory: Path, count: int, max_id: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps({"count": count, "max_article_id": max_id}))


class UpdateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for method in ("tfidf", "bm25", "vector"):
            write_manifest(self.root / method, 100, 100)
        self.calls = []

    def fake_build(self, method, out, max_id):
        self.calls.append((method, out.name, max_id))
        write_manifest(out, 103, 105)
        (out / "data.bin").write_text("new")
        return {"count": 103, "max_article_id": 105}

    def test_new_articles_are_added_and_sparse_indexes_swapped(self):
        (self.root / "bm25" / "data.bin").write_text("old")
        report = update(self.root, build=self.fake_build, latest=105)
        self.assertEqual(report, {"vector": 3, "tfidf": 3, "bm25": 3})
        self.assertEqual(self.calls, [("vector", "vector", None), ("tfidf", "tfidf.new", None), ("bm25", "bm25.new", None)])
        self.assertEqual((self.root / "bm25" / "data.bin").read_text(), "new")
        self.assertFalse((self.root / "bm25.new").exists() or (self.root / "bm25.old").exists())

    def test_nothing_new_builds_nothing(self):
        self.assertEqual(update(self.root, build=self.fake_build, latest=100), {"vector": 0, "tfidf": 0, "bm25": 0})
        self.assertEqual(self.calls, [])

    def test_swap_into_missing_live_directory(self):
        new = self.root / "x.new"
        write_manifest(new, 1, 1)
        swap_in(new, self.root / "x")
        self.assertTrue((self.root / "x" / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
