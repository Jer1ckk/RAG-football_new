"""Search served by TiDB Cloud, for hosting without the local index files (SEARCH_BACKEND=tidb).

The passages (chunks) live in the `chunks` table (sql/004_tidb_search.sql), each with its
bge-small embedding and a full-text index on its text:

- TidbBM25Retriever: TiDB full-text search (FTS_MATCH_WORD, ranked by BM25) over passages.
  Each passage starts with its article's title (see indexing/chunk.py); an article scores
  as its best passage. Note this is passage-level BM25, unlike the local article-level index.
- TidbVectorRetriever: cosine distance over the same passages (VEC_COSINE_DISTANCE),
  best passage per article, exactly like the local Chroma-based VectorRetriever.

Only light dependencies are needed (pymysql, numpy and, for queries, fastembed), so the
web process stays small enough for a 512 MB free server.
"""

import threading
from collections.abc import Callable, Sequence

import numpy as np

from sportsfinder.retrieval.base import Hit
from sportsfinder.retrieval.vector import DEFAULT_MODEL, QUERY_PREFIX

CANDIDATES_PER_RESULT = 5  # passages fetched per wanted article, so k distinct articles remain


class Connections:
    """One reusable database connection per thread (opening a TLS connection to TiDB is slow)."""

    def __init__(self, connect: Callable[[], object]):
        self._connect = connect
        self._local = threading.local()

    def get(self):
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = self._local.connection = self._connect()
        else:
            connection.ping(reconnect=True)
        return connection

    def query(self, sql: str, params: Sequence = ()) -> list[tuple]:
        connection = self.get()
        try:
            with connection.cursor() as cursor:
                cursor.execute(sql, list(params))
                return list(cursor.fetchall())
        except Exception:
            self._local.connection = None  # a broken connection is replaced on the next call
            try:
                connection.close()
            except Exception:
                pass
            raise


class FastEmbedEmbedder:
    """The same bge-small model as SentenceTransformerEmbedder, run with ONNX (no torch; ~150 MB)."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        import os

        from fastembed import TextEmbedding

        self.name = model_name
        # FASTEMBED_CACHE_PATH lets the build step download the model once into the app's folder.
        self.model = TextEmbedding(model_name, cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None)

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._normalize(np.array(list(self.model.embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        prefix = QUERY_PREFIX if "bge" in self.name.lower() else ""
        return self._normalize(np.array(list(self.model.embed([prefix + text])), dtype=np.float32))[0]


def vector_literal(vector: np.ndarray) -> str:
    """TiDB's text form of a VECTOR value: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vector) + "]"


def best_per_article(rows: list[tuple[int, float]], k: int) -> list[Hit]:
    """(article_id, score) rows for passages -> one hit per article, at its best passage's score."""
    best: dict[int, float] = {}
    for article_id, score in rows:
        article_id, score = int(article_id), float(score)
        if score > best.get(article_id, float("-inf")):
            best[article_id] = score
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]
    return [Hit(article_id, score, rank) for rank, (article_id, score) in enumerate(ranked, 1)]


class TidbBM25Retriever:
    name = "bm25"

    def __init__(self, db: Connections):
        self.db = db

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if not query.strip():
            return []
        rows = self.db.query(
            "SELECT article_id, FTS_MATCH_WORD(%s, text) AS score FROM chunks "
            "WHERE FTS_MATCH_WORD(%s, text) ORDER BY score DESC LIMIT %s",
            (query, query, k * CANDIDATES_PER_RESULT),
        )
        return [h for h in best_per_article(rows, k) if h.score > 0]


class TidbVectorRetriever:
    name = "vector"

    def __init__(self, db: Connections, embedder):
        self.db = db
        self.embedder = embedder

    def search(self, query: str, k: int = 10) -> list[Hit]:
        if not query.strip():
            return []
        vector = vector_literal(self.embedder.embed_query(query))
        rows = self.db.query(
            "SELECT article_id, 1 - VEC_COSINE_DISTANCE(embedding, %s) AS similarity FROM chunks "
            "ORDER BY VEC_COSINE_DISTANCE(embedding, %s) LIMIT %s",
            (vector, vector, k * CANDIDATES_PER_RESULT),
        )
        return best_per_article(rows, k)

    def best_passages(self, query: str, article_ids: list[int]) -> dict[int, str]:
        """For each article, the text of its passage closest to the query (what RAG shows the LLM)."""
        if not article_ids or not query.strip():
            return {}
        vector = vector_literal(self.embedder.embed_query(query))
        marks = ", ".join(["%s"] * len(article_ids))
        rows = self.db.query(
            f"SELECT article_id, text FROM chunks WHERE article_id IN ({marks}) "
            "ORDER BY VEC_COSINE_DISTANCE(embedding, %s)",
            (*[int(i) for i in article_ids], vector),
        )
        best: dict[int, str] = {}
        for article_id, text in rows:
            best.setdefault(int(article_id), text)  # rows arrive closest first
        return best


def corpus_stats(db: Connections) -> dict:
    """Shaped like the local index manifests, for /api/index/stats."""
    articles, latest = db.query("SELECT COUNT(*), MAX(crawled_at) FROM articles")[0]
    chunks, chunked_articles = db.query("SELECT COUNT(*), COUNT(DISTINCT article_id) FROM chunks")[0]
    built = latest.isoformat(timespec="seconds") + "+00:00" if latest else None
    return {
        "articles": int(articles),
        "vector": {"method": "vector", "count": int(chunked_articles), "chunks": int(chunks), "built_at": built},
    }
