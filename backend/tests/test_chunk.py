import unittest

from sportsfinder.indexing.chunk import chunk_article


def words(n):
    return " ".join(f"w{i}" for i in range(n))


class ChunkTest(unittest.TestCase):
    def test_short_article_is_one_chunk(self):
        chunks = chunk_article(7, "Title", words(100))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].id, "7-0")
        self.assertTrue(chunks[0].text.startswith("Title\nw0 "))

    def test_windows_overlap(self):
        chunks = chunk_article(1, "T", words(600), size=250, overlap=50)
        bodies = [c.text.split("\n", 1)[1].split() for c in chunks]
        self.assertEqual([b[0] for b in bodies], ["w0", "w200", "w400"])
        self.assertEqual([len(b) for b in bodies], [250, 250, 200])
        self.assertEqual(bodies[0][-50:], bodies[1][:50])

    def test_no_chunk_made_only_of_overlap(self):
        # 250 words fit in one chunk; a second chunk would repeat words 200-249 and add nothing.
        self.assertEqual(len(chunk_article(1, "T", words(250))), 1)
        self.assertEqual(len(chunk_article(1, "T", words(260))), 2)

    def test_every_word_covered(self):
        for n in (1, 249, 250, 251, 449, 450, 451, 1000):
            covered = set()
            for c in chunk_article(1, "T", words(n)):
                covered.update(c.text.split("\n", 1)[1].split())
            self.assertEqual(len(covered), n, n)

    def test_empty_content_keeps_title(self):
        self.assertEqual([c.text for c in chunk_article(1, "Only title", "")], ["Only title"])

    def test_bad_overlap(self):
        with self.assertRaises(ValueError):
            chunk_article(1, "T", "x", size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
