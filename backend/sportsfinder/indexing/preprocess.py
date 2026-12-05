"""Shared text preprocessing for the sparse indexes (TF-IDF and BM25).

Both methods use the same analyzer so their evaluation results are comparable.
"""

import re
import unicodedata
from dataclasses import dataclass

import Stemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_stemmer = Stemmer.Stemmer("english")


@dataclass(frozen=True)
class Analyzer:
    """Turns text into index terms. Flags exist so evaluation can compare variants."""

    stem: bool = True
    remove_stopwords: bool = True
    min_length: int = 2

    def __call__(self, text: str) -> list[str]:
        return self.analyze(text)

    def analyze(self, text: str) -> list[str]:
        tokens = [t.split("'")[0] for t in TOKEN.findall(normalize(text))]
        tokens = [t for t in tokens if len(t) >= self.min_length]
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
        if self.stem:
            tokens = _stemmer.stemWords(tokens)
        return tokens


def normalize(text: str) -> str:
    """Lowercase and strip accents, so "Mbappé" and "mbappe" match."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def document_text(title: str, content: str) -> str:
    """Index text for an article; the title is repeated once to weight it higher."""
    return f"{title}\n{title}\n{content}"


DEFAULT_ANALYZER = Analyzer()
