"""FastAPI application: search, index inspection and evaluation results.

    cd backend && uvicorn sportsfinder.api.app:app --reload
    open http://localhost:8000
"""

import csv
import json
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from sportsfinder.config import INDEX_DIR, PROJECT_ROOT
from sportsfinder.indexing.corpus import Article
from sportsfinder.retrieval.base import Retriever

FRONTEND_DIR = PROJECT_ROOT / "frontend"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
SNIPPET_WORDS = 45

ArticleLookup = Callable[[list[int]], dict[int, Article]]


@dataclass
class SearchEngine:
    """Everything the routes need; built once at startup (or by tests with fakes)."""

    retrievers: dict[str, Retriever]
    articles: ArticleLookup
    tfidf: object | None = None  # TfidfRetriever, used by the index explorer
    index_dir: Path = INDEX_DIR
    results_dir: Path = RESULTS_DIR
    recency: Callable[[Retriever], Retriever] | None = None
    loaded_at: datetime = field(default_factory=datetime.now)


def load_engine() -> SearchEngine:
    from sportsfinder.indexing import corpus
    from sportsfinder.retrieval.__main__ import load, published_lookup
    from sportsfinder.retrieval.hybrid import HybridRetriever
    from sportsfinder.retrieval.recency import RecencyRetriever

    retrievers = {m: load(m, INDEX_DIR / m) for m in ("tfidf", "bm25", "vector")}
    retrievers["hybrid"] = HybridRetriever([retrievers["bm25"], retrievers["vector"]])

    def articles(ids: list[int]) -> dict[int, Article]:
        connection = corpus.connect()
        try:
            return corpus.fetch_articles(connection, ids)
        finally:
            connection.close()

    return SearchEngine(
        retrievers=retrievers,
        articles=articles,
        tfidf=retrievers["tfidf"],
        recency=lambda inner: RecencyRetriever(inner, published_lookup),
    )


def snippet(text: str, words: int = SNIPPET_WORDS) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + (" …" if len(parts) > words else "")


def create_app(engine_factory: Callable[[], SearchEngine] = load_engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine_factory()
        yield

    app = FastAPI(title="SportsFinder", lifespan=lifespan)

    def engine() -> SearchEngine:
        return app.state.engine

    @app.get("/api/search")
    def search(
        q: str = Query(..., min_length=1, max_length=300),
        method: str = "hybrid",
        k: int = Query(10, ge=1, le=50),
        recency: bool = False,
    ):
        e = engine()
        if method not in e.retrievers:
            raise HTTPException(400, f"Unknown method {method!r}; choose from {sorted(e.retrievers)}")
        retriever = e.retrievers[method]
        if recency:
            if e.recency is None:
                raise HTTPException(400, "Recency boost is not available")
            retriever = e.recency(retriever)
        started = time.perf_counter()
        hits = retriever.search(q, k)
        elapsed_ms = (time.perf_counter() - started) * 1000
        articles = e.articles([h.article_id for h in hits])
        results = []
        for h in hits:
            a = articles.get(h.article_id)
            if a is None:  # indexed but no longer in MySQL
                continue
            results.append({
                "rank": h.rank,
                "article_id": h.article_id,
                "score": round(h.score, 4),
                "title": a.title,
                "source": a.source,
                "published_at": a.published_at.isoformat() if a.published_at else None,
                "url": a.url,
                "snippet": snippet(a.content),
            })
        return {"query": q, "method": method, "recency": recency, "took_ms": round(elapsed_ms, 1),
                "results": results}

    @app.get("/api/index/term/{word}")
    def term(word: str, limit: int = Query(10, ge=1, le=100)):
        from sportsfinder.indexing.inspect import term_info

        e = engine()
        if e.tfidf is None:
            raise HTTPException(503, "TF-IDF index not loaded")
        info = term_info(e.tfidf, word, limit)
        if info is None:
            raise HTTPException(400, f"{word!r} is not a single index term (stopword, too short, or several words)")
        titles = e.articles([p.article_id for p in info.postings])
        return {
            "word": info.query, "term": info.term, "df": info.df, "idf": round(info.idf, 4),
            "postings": [{"article_id": p.article_id, "weight": round(p.weight, 4), "doc_length": p.doc_length,
                          "title": titles[p.article_id].title if p.article_id in titles else None}
                         for p in info.postings],
        }

    @app.get("/api/index/stats")
    def stats():
        from sportsfinder.indexing.inspect import index_stats

        e = engine()
        manifests = {}
        for method in ("tfidf", "bm25", "vector"):
            path = e.index_dir / method / "manifest.json"
            if path.exists():
                manifests[method] = json.loads(path.read_text(encoding="utf-8"))
        body = {"methods": sorted(e.retrievers), "indexes": manifests,
                "loaded_at": e.loaded_at.isoformat(timespec="seconds")}
        if e.tfidf is not None:
            body["tfidf"] = index_stats(e.tfidf)
        return body

    @app.get("/api/eval/results")
    def eval_results():
        e = engine()
        tables = {}
        for name in ("results", "by_type"):
            path = e.results_dir / f"{name}.csv"
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    tables[name] = [
                        {key: (value if key == "method" else float(value)) for key, value in row.items()}
                        for row in csv.DictReader(f)
                    ]
        if not tables:
            raise HTTPException(404, "No evaluation results yet; run python evaluation/run_eval.py")
        return tables

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


app = create_app()
