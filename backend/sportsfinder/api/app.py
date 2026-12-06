"""FastAPI application: search, index inspection and evaluation results.

    cd backend && uvicorn sportsfinder.api.app:app --reload
    open http://localhost:8000
"""

import csv
import json
import re
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sportsfinder.config import INDEX_DIR, PROJECT_ROOT
from sportsfinder.indexing.corpus import Article
from sportsfinder.retrieval.base import Retriever

FRONTEND_DIR = PROJECT_ROOT / "frontend"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
SNIPPET_WORDS = 45
RELOAD_CHECK_SECONDS = 10  # how often requests check whether the indexes changed on disk
RAG_SOURCES = 8   # passages given to the LLM
RAG_DEPTH = 15    # results searched to find them
PASSAGE_WORDS = 300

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
    # (question, article ids) -> best passage per article; None falls back to the article opening
    passages: Callable[[str, list[int]], dict[int, str]] | None = None
    llm_factory: Callable[[], object] | None = None  # builds the LLM per request, so .env edits apply
    loaded_at: datetime = field(default_factory=datetime.now)
    # Returns something that changes when the index files change (manifest times); None = never reload.
    version: Callable[[], object] | None = None
    loaded_version: object = None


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

    from sportsfinder.rag.providers import llm_from_env

    def version() -> tuple:
        return tuple((INDEX_DIR / m / "manifest.json").stat().st_mtime_ns
                     if (INDEX_DIR / m / "manifest.json").exists() else 0 for m in ("tfidf", "bm25", "vector"))

    return SearchEngine(
        version=version,
        loaded_version=version(),
        retrievers=retrievers,
        articles=articles,
        tfidf=retrievers["tfidf"],
        recency=lambda inner: RecencyRetriever(inner, published_lookup),
        passages=retrievers["vector"].best_passages,
        llm_factory=llm_from_env,
    )


def snippet(text: str, words: int = SNIPPET_WORDS) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + (" …" if len(parts) > words else "")


def distinct_by_title(results: list[dict]) -> list[dict]:
    """Drop re-published copies (same title, different id) so each passage adds new information."""
    seen, kept = set(), []
    for r in results:
        key = re.sub(r"\W+", " ", r["title"].lower()).strip()
        if key not in seen:
            seen.add(key)
            kept.append(r)
    return kept


class AskRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=300)
    method: str = "hybrid"
    recency: bool = False


def create_app(engine_factory: Callable[[], SearchEngine] = load_engine, refresher=None) -> FastAPI:
    """refresher: an api.scheduler.Refresher to run the hourly crawl + index update, or None."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine_factory()
        if refresher is not None:
            refresher.start()
        yield
        if refresher is not None:
            refresher.stop()

    app = FastAPI(title="SportsFinder", lifespan=lifespan)
    reload_state = {"checked": 0.0, "running": False}

    def reload_in_background() -> None:
        try:
            app.state.engine = engine_factory()  # searches keep using the old engine until this finishes
        finally:
            reload_state["running"] = False

    def engine() -> SearchEngine:
        e = app.state.engine
        now = time.monotonic()
        if e.version and not reload_state["running"] and now - reload_state["checked"] >= RELOAD_CHECK_SECONDS:
            reload_state["checked"] = now
            if e.version() != e.loaded_version:
                reload_state["running"] = True
                threading.Thread(target=reload_in_background, daemon=True).start()
        return e

    def run_search(q: str, method: str, k: int, recency: bool) -> tuple[list[dict], dict[int, Article], float]:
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
                "rank": len(results) + 1,
                "article_id": h.article_id,
                "score": round(h.score, 4),
                "title": a.title,
                "source": a.source,
                "published_at": a.published_at.isoformat() if a.published_at else None,
                "url": a.url,
                "snippet": snippet(a.content),
            })
        return results, articles, elapsed_ms

    @app.get("/api/search")
    def search(
        q: str = Query(..., min_length=1, max_length=300),
        method: str = "hybrid",
        k: int = Query(10, ge=1, le=50),
        recency: bool = False,
    ):
        results, _, elapsed_ms = run_search(q, method, k, recency)
        return {"query": q, "method": method, "recency": recency, "took_ms": round(elapsed_ms, 1),
                "results": results}

    @app.post("/api/ask")
    def ask(body: AskRequest):
        from sportsfinder.rag.answer import Source, answer_question
        from sportsfinder.rag.providers import LLMError

        e = engine()
        started = time.perf_counter()
        results, articles, search_ms = run_search(body.q, body.method, RAG_DEPTH, body.recency)
        top = distinct_by_title(results)[:RAG_SOURCES]
        ids = [r["article_id"] for r in top]
        passages = e.passages(body.q, ids) if e.passages else {}
        sources = [
            Source(number=r["rank"], article_id=r["article_id"], title=r["title"], source=r["source"],
                   published_at=articles[r["article_id"]].published_at, url=r["url"],
                   passage=passages.get(r["article_id"]) or snippet(articles[r["article_id"]].content, PASSAGE_WORDS))
            for r in top
        ]
        try:
            if e.llm_factory is None:
                raise LLMError("no language model is configured")
            llm = e.llm_factory()
        except LLMError as error:
            llm, setup_error = None, str(error)
        if llm is None:
            answer_text, cited, model, error = None, [], None, setup_error
        else:
            answer = answer_question(body.q, sources, llm)
            answer_text, cited, model, error = answer.text, answer.cited, answer.model, answer.error
        return {
            "query": body.q, "method": body.method, "recency": body.recency,
            "answer": answer_text, "cited": cited, "model": model, "error": error,
            "sources": [s.number for s in sources],
            "took_ms": round((time.perf_counter() - started) * 1000, 1), "search_ms": round(search_ms, 1),
            "results": results,
        }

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
        body["refresh"] = refresher.status() if refresher is not None else None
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


def _default_app() -> FastAPI:
    from sportsfinder.api.scheduler import Refresher

    return create_app(refresher=Refresher.from_env())


app = _default_app()
