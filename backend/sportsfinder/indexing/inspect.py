"""Look inside the inverted index: document frequency, idf and posting lists.

The TF-IDF matrix stored column by column is the inverted index: the column for a term
lists every article containing it (the posting list), with that article's weight.
"""

from dataclasses import dataclass

import numpy as np

from sportsfinder.retrieval.tfidf import TfidfRetriever


@dataclass(frozen=True)
class Posting:
    article_id: int
    weight: float  # the term's TF-IDF weight in this article
    doc_length: int


@dataclass(frozen=True)
class TermInfo:
    query: str
    term: str  # after preprocessing, e.g. "injuries" -> "injuri"
    df: int
    idf: float
    postings: list[Posting]  # highest weight first, at most `limit`


def term_info(index: TfidfRetriever, word: str, limit: int = 10) -> TermInfo | None:
    terms = index.analyzer(word)
    if len(terms) != 1:
        return None
    term = terms[0]
    column = index.vectorizer.vocabulary_.get(term)
    if column is None:
        return TermInfo(word, term, 0, 0.0, [])
    postings = index.matrix[:, column].tocsc()
    rows, weights = postings.indices, postings.data
    order = np.lexsort((index.article_ids[rows], -weights))[:limit]
    return TermInfo(
        query=word,
        term=term,
        df=int(rows.size),
        idf=float(index.vectorizer.idf_[column]),
        postings=[Posting(int(index.article_ids[rows[i]]), float(weights[i]), int(index.doc_lengths[rows[i]]))
                  for i in order],
    )


def index_stats(index: TfidfRetriever, top: int = 20) -> dict:
    df = np.bincount(index.matrix.indices, minlength=index.matrix.shape[1])
    vocabulary = index.vectorizer.get_feature_names_out()
    most_common = np.argsort(-df, kind="stable")[:top]
    return {
        "documents": int(index.matrix.shape[0]),
        "vocabulary_size": int(vocabulary.size),
        "postings": int(index.matrix.nnz),
        "avg_doc_length": float(index.doc_lengths.mean()) if index.doc_lengths.size else 0.0,
        "terms_in_one_document": int((df == 1).sum()),
        "most_common_terms": [(str(vocabulary[i]), int(df[i])) for i in most_common],
    }
