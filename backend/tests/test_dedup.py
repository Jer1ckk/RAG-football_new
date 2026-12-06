import unittest

from sportsfinder.dedup import clean, content_hash, find_duplicates, is_near_duplicate, jaccard, shingles

BODY = ("Arne Slot has confirmed that Liverpool will be without the injured Mohamed Salah for their "
        "Premier League clash with Manchester United on Sunday. Salah was replaced by Jeremie Frimpong "
        "in the 59th minute of the 3-1 win over Crystal Palace last weekend after stretching for the ball. "
        "The Egyptian forward left the pitch to a standing ovation and was seen holding his hamstring. "
        "Slot said the club would assess him over the coming days but admitted the timing was cruel, "
        "with Liverpool chasing a top-four finish and only a handful of league games remaining. "
        "Hugo Ekitike is likely to lead the line, with Cody Gakpo and Federico Chiesa competing to start.")
THIRD = ("Bayern Munich were held to a 2-2 draw by Augsburg after Manuel Neuer gifted the visitors an "
         "opener inside nine seconds, the fastest goal in Bundesliga history. The veteran goalkeeper "
         "misjudged a heavy touch and Robin Fellhauer slid the ball into an empty net. Neuer apologised "
         "after the match, calling it a silly mistake, and Vincent Kompany defended his captain.")
OTHER = ("Portugal travel to Cardiff on Tuesday night knowing that avoiding defeat against Wales will "
         "secure top spot in the group. Roberto Martinez is expected to rotate his squad after a long "
         "season, with several regulars rested ahead of the final round of qualifying fixtures next month.")


class DedupTest(unittest.TestCase):
    def test_clean_ignores_case_accents_and_punctuation(self):
        self.assertEqual(clean("Salah´s  Injury — Mbappé!"), "salah s injury mbappe")

    def test_hash_matches_copies_with_different_apostrophes(self):
        self.assertEqual(content_hash(BODY), content_hash(BODY.replace("'", "´").upper()))
        self.assertIsNone(content_hash("Video only."))  # too short to fingerprint

    def test_jaccard(self):
        self.assertEqual(jaccard({"a", "b"}, {"b", "c"}), 1 / 3)
        self.assertEqual(len(shingles("one two three four five six")), 2)

    def test_near_duplicate_tolerates_small_edits(self):
        edited = BODY.replace("last weekend", "on Saturday")
        self.assertTrue(is_near_duplicate(BODY, edited))
        self.assertFalse(is_near_duplicate(BODY, OTHER))

    def test_find_duplicates_keeps_oldest(self):
        rows = [
            (5, "Injured Salah to miss Man Utd trip", BODY),
            (2, "Injured Salah to miss Man Utd trip", BODY.replace("last weekend", "on Saturday")),
            (9, "A different title", BODY),                      # same text, other title: exact copy
            (3, "Prediction: Wales vs Portugal", OTHER),
            (4, "Prediction: Wales vs Portugal", THIRD),         # same title, different text: kept
        ]
        self.assertEqual(find_duplicates(rows), {5: 2, 9: 2})


if __name__ == "__main__":
    unittest.main()
