import unittest
from datetime import datetime
from unittest.mock import patch

from sportsfinder.indexing import corpus


class FakeCursor:
    def __init__(self, rows):
        self.rows, self.executed = rows, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.executed.append((sql, params))

    def fetchall(self):
        sql, params = self.executed[-1]
        rows = [r for r in self.rows if "id > %s" not in sql or r[0] > params[0]]
        return rows[: params[-1]] if "LIMIT" in sql else rows

    def fetchone(self):
        return (len(self.rows),)


class FakeConnection:
    def __init__(self, rows):
        self.cursor_obj = FakeCursor(rows)

    def cursor(self):
        return self.cursor_obj


ROWS = [
    (1, "Salah injured", "Body one", datetime(2026, 12, 1), "goal", "https://a/1"),
    (2, "Arsenal win", "Body two", None, "soccernews", "https://a/2"),
]


class CorpusTest(unittest.TestCase):
    def test_iter_articles_pages_by_id(self):
        rows = [(i, f"T{i}", "body", None, "goal", f"https://a/{i}") for i in range(1, 6)]
        connection = FakeConnection(rows)
        articles = list(corpus.iter_articles(connection, page_size=2))
        self.assertEqual([a.id for a in articles], [1, 2, 3, 4, 5])
        params = [p for _, p in connection.cursor_obj.executed]
        self.assertEqual(params, [[2], [2, 2], [4, 2]])  # each page continues after the last id
        self.assertIn("ORDER BY id LIMIT %s", connection.cursor_obj.executed[0][0])

    def test_iter_articles_fields(self):
        articles = list(corpus.iter_articles(FakeConnection(ROWS)))
        self.assertEqual([a.id for a in articles], [1, 2])
        self.assertIsNone(articles[1].published_at)

    def test_id_bounds(self):
        connection = FakeConnection([])
        list(corpus.iter_articles(connection, min_id=10, max_id=20))
        sql, params = connection.cursor_obj.executed[0]
        self.assertIn("WHERE id > %s AND id <= %s", sql)
        self.assertEqual(params, [10, 20, 1000])

    def test_count(self):
        self.assertEqual(corpus.count_articles(FakeConnection(ROWS), max_id=5), 2)

    def test_missing_settings_raise(self):
        from sportsfinder import config
        with patch.object(config, "load_dotenv"), patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DB_HOST"):
                config.database_settings()


if __name__ == "__main__":
    unittest.main()
