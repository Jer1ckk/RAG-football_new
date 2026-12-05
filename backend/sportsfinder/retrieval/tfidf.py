"""TF-IDF retrieval with cosine similarity (scikit-learn).

The fitted document-term matrix, stored column-wise by term, is the inverted index:
column j lists every article containing term j with its weight (the posting list).
"""

from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from sportsfinder.indexing.preprocess import Analyzer
from sportsfinder.retrieval.base import Hit, read_manifest, top_k, write_manifest


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, vectorizer: TfidfVectorizer, matrix: sparse.csr_matrix, article_ids: np.ndarray):
        self.vectorizer = vectorizer
        self.matrix = matrix  # rows: articles, columns: terms, rows L2-normalized
        self.article_ids = article_ids

    @classmethod
    def build(cls, docs: Iterable[tuple[int, str]], analyzer: Analyzer | None = None) -> "TfidfRetriever":
        ids, texts = [], []
        for article_id, text in docs:
            ids.append(article_id)
            texts.append(text)
        vectorizer = TfidfVectorizer(
            analyzer=analyzer or Analyzer(), sublinear_tf=True, min_df=1, dtype=np.float32
        )
        matrix = vectorizer.fit_transform(texts).tocsr()
        return cls(vectorizer, matrix, np.asarray(ids, dtype=np.int64))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        query_vector = self.vectorizer.transform([query])
        if query_vector.nnz == 0:
            return []
        scores = (self.matrix @ query_vector.T).toarray().ravel()  # cosine: both sides are unit length
        return top_k(self.article_ids, scores, k)

    def save(self, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, directory / "vectorizer.joblib")
        sparse.save_npz(directory / "matrix.npz", self.matrix)
        np.save(directory / "article_ids.npy", self.article_ids)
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
        )
