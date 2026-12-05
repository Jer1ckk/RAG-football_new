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

    def __iter__(self):
        return iter(self.rows)

    def fetchone(self):
        return (len(self.rows),)


class FakeConnection:
    def __init__(self, rows):
        self.cursor_obj = FakeCursor(rows)
        self.cursor_classes = []

    def cursor(self, cursor_class=None):
        self.cursor_classes.append(cursor_class)
        return self.cursor_obj


ROWS = [
    (1, "Salah injured", "Body one", datetime(2026, 12, 1), "goal", "https://a/1"),
    (2, "Arsenal win", "Body two", None, "soccernews", "https://a/2"),
]


class CorpusTest(unittest.TestCase):
    def test_iter_articles_streams_with_server_side_cursor(self):
        connection = FakeConnection(ROWS)
        articles = list(corpus.iter_articles(connection))
        self.assertEqual([a.id for a in articles], [1, 2])
        self.assertIsNone(articles[1].published_at)
        self.assertIs(connection.cursor_classes[0], corpus.pymysql.cursors.SSCursor)
        sql, params = connection.cursor_obj.executed[0]
        self.assertIn("ORDER BY id", sql)
        self.assertEqual(params, [])

    def test_id_bounds(self):
        connection = FakeConnection([])
        list(corpus.iter_articles(connection, min_id=10, max_id=20))
        sql, params = connection.cursor_obj.executed[0]
        self.assertIn("WHERE id > %s AND id <= %s", sql)
        self.assertEqual(params, [10, 20])

    def test_count(self):
        self.assertEqual(corpus.count_articles(FakeConnection(ROWS), max_id=5), 2)

    def test_missing_settings_raise(self):
        from sportsfinder import config
        with patch.object(config, "load_dotenv"), patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DB_HOST"):
                config.database_settings()


if __name__ == "__main__":
    unittest.main()
