"""BM25 retrieval (bm25s), using the same analyzer as TF-IDF.

score(d, q) = sum over query terms t of
    idf(t) * tf(t, d) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)).

This is Lucene's variant: the textbook formula multiplies by (k1 + 1), a constant that rescales
every score equally and so never changes the ranking.
"""

import json
from collections.abc import Iterable
from pathlib import Path

import bm25s
import numpy as np

from sportsfinder.indexing.preprocess import Analyzer
from sportsfinder.retrieval.base import Hit, read_manifest, top_k, write_manifest


class Bm25Retriever:
    name = "bm25"

    def __init__(self, model: bm25s.BM25, article_ids: np.ndarray, analyzer: Analyzer):
        self.model = model
        self.article_ids = article_ids
        self.analyzer = analyzer

    @classmethod
    def build(
        cls, docs: Iterable[tuple[int, str]], analyzer: Analyzer | None = None, k1: float = 1.5, b: float = 0.75
    ) -> "Bm25Retriever":
        analyzer = analyzer or Analyzer()
        ids, tokens = [], []
        for article_id, text in docs:
            ids.append(article_id)
            tokens.append(analyzer(text))
        model = bm25s.BM25(k1=k1, b=b, method="lucene")
        model.index(tokens, show_progress=False)
        return cls(model, np.asarray(ids, dtype=np.int64), analyzer)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        terms = [t for t in self.analyzer(query) if t in self.model.vocab_dict]
        if not terms:
            return []
        return top_k(self.article_ids, self.model.get_scores(terms), k)

    def save(self, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(str(directory), show_progress=False)
        np.save(directory / "article_ids.npy", self.article_ids)
        a = self.analyzer
        analyzer = {"stem": a.stem, "remove_stopwords": a.remove_stopwords, "min_length": a.min_length}
        (directory / "analyzer.json").write_text(json.dumps(analyzer), encoding="utf-8")
        return write_manifest(
            directory, self.name, self.article_ids,
            vocabulary_size=len(self.model.vocab_dict), k1=self.model.k1, b=self.model.b,
        )

    @classmethod
    def load(cls, directory: Path) -> "Bm25Retriever":
        read_manifest(directory)
        model = bm25s.BM25.load(str(directory), show_progress=False, verbosity=0)
        analyzer = Analyzer(**json.loads((directory / "analyzer.json").read_text(encoding="utf-8")))
        return cls(model, np.load(directory / "article_ids.npy"), analyzer)
