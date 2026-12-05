"""TF-IDF retrieval with cosine similarity (scikit-learn).

The fitted document-term matrix, stored column-wise by term, is the inverted index:
column j lists every article containing term j with its weight (the posting list).
"""

from collections.abc import Iterable
from pathlib import Path

import json

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from sportsfinder.indexing.preprocess import Analyzer
from sportsfinder.retrieval.base import Hit, read_manifest, top_k, write_manifest


def _pretokenized(tokens: list[str]) -> list[str]:
    """Documents are analyzed once before fitting; the vectorizer receives token lists."""
    return tokens


class TfidfRetriever:
    name = "tfidf"

    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        matrix: sparse.csr_matrix,
        article_ids: np.ndarray,
        doc_lengths: np.ndarray,
        analyzer: Analyzer,
    ):
        self.vectorizer = vectorizer
        self.matrix = matrix  # rows: articles, columns: terms, rows L2-normalized
        self.article_ids = article_ids
        self.doc_lengths = doc_lengths  # number of index terms per article
        self.analyzer = analyzer

    @classmethod
    def build(cls, docs: Iterable[tuple[int, str]], analyzer: Analyzer | None = None) -> "TfidfRetriever":
        analyzer = analyzer or Analyzer()
        ids, token_lists = [], []
        for article_id, text in docs:
            ids.append(article_id)
            token_lists.append(analyzer(text))
        vectorizer = TfidfVectorizer(analyzer=_pretokenized, sublinear_tf=True, min_df=1, dtype=np.float32)
        matrix = vectorizer.fit_transform(token_lists).tocsr()
        lengths = np.fromiter((len(t) for t in token_lists), dtype=np.int32, count=len(token_lists))
        return cls(vectorizer, matrix, np.asarray(ids, dtype=np.int64), lengths, analyzer)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        query_vector = self.vectorizer.transform([self.analyzer(query)])
        if query_vector.nnz == 0:
            return []
        scores = (self.matrix @ query_vector.T).toarray().ravel()  # cosine: both sides are unit length
        return top_k(self.article_ids, scores, k)

    def save(self, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, directory / "vectorizer.joblib")
        sparse.save_npz(directory / "matrix.npz", self.matrix)
        np.save(directory / "article_ids.npy", self.article_ids)
        np.save(directory / "doc_lengths.npy", self.doc_lengths)
        a = self.analyzer
        analyzer = {"stem": a.stem, "remove_stopwords": a.remove_stopwords, "min_length": a.min_length}
        (directory / "analyzer.json").write_text(json.dumps(analyzer), encoding="utf-8")
        return write_manifest(
            directory, self.name, self.article_ids, vocabulary_size=len(self.vectorizer.vocabulary_)
        )

    @classmethod
    def load(cls, directory: Path) -> "TfidfRetriever":
        read_manifest(directory)
        return cls(
            joblib.load(directory / "vectorizer.joblib"),
            sparse.load_npz(directory / "matrix.npz").tocsr(),
            np.load(directory / "article_ids.npy"),
            np.load(directory / "doc_lengths.npy"),
            Analyzer(**json.loads((directory / "analyzer.json").read_text(encoding="utf-8"))),
        )
