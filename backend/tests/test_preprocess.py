import unittest

from sportsfinder.indexing.preprocess import Analyzer, document_text, normalize


class PreprocessTest(unittest.TestCase):
    def test_accents_and_case(self):
        self.assertEqual(normalize("Mbappé SCORES"), "mbappe scores")
        self.assertEqual(Analyzer()("Mbappé"), Analyzer()("mbappe"))

    def test_default_pipeline(self):
        self.assertEqual(
            Analyzer()("The strikers were scoring goals in Liverpool's matches"),
            ["striker", "score", "goal", "liverpool", "match"],
        )

    def test_flags(self):
        text = "The players are running"
        self.assertEqual(Analyzer(stem=False)(text), ["players", "running"])
        self.assertEqual(Analyzer(remove_stopwords=False, stem=False)(text), ["the", "players", "are", "running"])

    def test_numbers_kept_single_chars_dropped(self):
        self.assertEqual(Analyzer()("Won 3-1 in 2026, a record"), ["won", "2026", "record"])

    def test_deterministic(self):
        text = "Arsenal beat Chelsea at the Emirates"
        self.assertEqual(Analyzer()(text), Analyzer()(text))

    def test_document_text_repeats_title(self):
        self.assertEqual(document_text("T", "body"), "T\nT\nbody")


if __name__ == "__main__":
    unittest.main()
