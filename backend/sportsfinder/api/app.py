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

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sportsfinder.api.limits import AnswerCache, AskLimiter, LimitReached, client_ip
from sportsfinder.config import ENV_PATH, INDEX_DIR, PROJECT_ROOT
from sportsfinder.indexing.corpus import Article
from sportsfinder.retrieval.base import Retriever

FRONTEND_DIR = PROJECT_ROOT / "frontend"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
SNIPPET_WORDS = 45
RELOAD_CHECK_SECONDS = 10  # how often requests check whether the indexes changed on disk
PAGE_SIZE = 10     # results per page in the frontend
RAG_SOURCES = 8   # passages given to the LLM (ASK_PASSAGES overrides it)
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
    # Article and passage counts when there are no local index manifests (TiDB-hosted search)
    stats: Callable[[], dict] | None = None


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


def load_tidb_engine() -> SearchEngine:
    """Search served by TiDB Cloud (SEARCH_BACKEND=tidb): no local index files, no torch or ChromaDB."""
    from sportsfinder.indexing import corpus
    from sportsfinder.rag.providers import llm_from_env
    from sportsfinder.retrieval.hybrid import HybridRetriever
    from sportsfinder.retrieval.recency import RecencyRetriever
    from sportsfinder.retrieval.tidb import (Connections, FastEmbedEmbedder, TidbBM25Retriever,
                                             TidbVectorRetriever, corpus_stats)

    db = Connections(corpus.connect)
    vector = TidbVectorRetriever(db, FastEmbedEmbedder())
    retrievers = {"bm25": TidbBM25Retriever(db), "vector": vector}
    retrievers["hybrid"] = HybridRetriever([retrievers["bm25"], vector])

    def articles(ids: list[int]) -> dict[int, Article]:
        return corpus.fetch_articles(db.get(), ids)

    def published(ids: list[int]):
        return {i: a.published_at for i, a in articles(ids).items()}

    return SearchEngine(
        retrievers=retrievers,
        articles=articles,
        recency=lambda inner: RecencyRetriever(inner, published),
        passages=vector.best_passages,
        llm_factory=llm_from_env,
        stats=lambda: corpus_stats(db),
    )


def snippet(text: str, words: int = SNIPPET_WORDS) -> str:
    parts = text.split()
    return " ".join(parts[:words]) + (" …" if len(parts) > words else "")


def fuse_rankings(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion of result lists; ranks are renumbered and scores become RRF scores."""
    scores: dict[int, float] = {}
    rows: dict[int, dict] = {}
    for ranking in rankings:
        for r in ranking:
            scores[r["article_id"]] = scores.get(r["article_id"], 0.0) + 1 / (k + r["rank"])
            rows.setdefault(r["article_id"], r)
    ordered = sorted(scores, key=lambda a: (-scores[a], a))
    return [{**rows[a], "rank": i, "score": round(scores[a], 4)} for i, a in enumerate(ordered, 1)]


def distinct_by_title(results: list[dict]) -> list[dict]:
    """Drop re-published copies (same title, different id) so each passage adds new information."""
    seen, kept = set(), []
    for r in results:
        key = re.sub(r"\W+", " ", r["title"].lower()).strip()
        if key not in seen:
            seen.add(key)
            kept.append(r)
    return kept


class GradeRequest(BaseModel):
    grade: int | None = Field(None, ge=0, le=2)  # None clears the grade


HANDCHECK_FIELDS = ("query_id", "article_id", "query", "information_need", "title", "opening_text")
GRADE_COLUMN = "your_grade (0/1/2)"
handcheck_lock = threading.Lock()


def read_handcheck(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_handcheck(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)  # a crash mid-write never leaves a half-written file


class AskRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=300)
    method: str = "hybrid"
    recency: bool = False


def create_app(engine_factory: Callable[[], SearchEngine] = load_engine, refresher=None, topup=None,
               public: bool = False, limiter: AskLimiter | None = None, cache: AnswerCache | None = None,
               rag_sources: int = RAG_SOURCES) -> FastAPI:
    """refresher: api.scheduler.Refresher for the hourly crawl + index update, or None.
    topup: api.freshness.TopUp for on-demand checks during a search, or None.
    public: block hand-check edits. limiter, cache: Ask limits and repeated-answer cache, or None."""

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

    def freshness(q: str, results: list[dict], judge: int | None = None) -> dict:
        """Check the sites if the results are all old, and find matches among not-yet-indexed articles.
        judge: decide "old" from only the first this-many results (None = all of them)."""
        if topup is None:
            return {"fresh": [], "freshness": None}
        published = [datetime.fromisoformat(r["published_at"]) if r["published_at"] else None
                     for r in results[:judge]]
        checked_now = topup.maybe_check(published)
        fresh = [{
            "article_id": a.id, "score": round(score, 4), "title": a.title, "source": a.source,
            "published_at": a.published_at.isoformat() if a.published_at else None,
            "url": a.url, "snippet": snippet(a.content),
        } for a, score in topup.search(q, 3, exclude={r["article_id"] for r in results})]
        return {"fresh": fresh, "freshness": {**topup.status(), "checked_now": checked_now}}

    @app.get("/api/search")
    def search(
        q: str = Query(..., min_length=1, max_length=300),
        method: str = "hybrid",
        k: int = Query(10, ge=1, le=50),
        recency: bool = False,
    ):
        results, _, elapsed_ms = run_search(q, method, k, recency)
        return {"query": q, "method": method, "recency": recency, "took_ms": round(elapsed_ms, 1),
                "results": results, **freshness(q, results, judge=PAGE_SIZE)}

    def prepare_ask(body: AskRequest):
        """Everything before the model writes: (all results, sources, response fields, model, setup error)."""
        from sportsfinder.rag.answer import Source
        from sportsfinder.rag.providers import LLMError

        e = engine()
        results, articles, search_ms = run_search(body.q, body.method, RAG_DEPTH, body.recency)
        if not body.recency and e.recency is not None:
            # Answers must not present old news as current, so fuse the relevance ranking with the
            # recency-boosted one (RRF): relevant recent articles rise, key older ones stay.
            recent, recent_articles, recent_ms = run_search(body.q, body.method, RAG_DEPTH, True)
            results = fuse_rankings([results, recent])[:RAG_DEPTH]
            articles = {**articles, **recent_articles}
            search_ms += recent_ms
        # The page lists exactly the articles the LLM reads, numbered 1..n to match the citations.
        top = [{**r, "rank": i} for i, r in enumerate(distinct_by_title(results)[:rag_sources], 1)]
        ids = [r["article_id"] for r in top]
        passages = e.passages(body.q, ids) if e.passages else {}
        sources = [
            Source(number=r["rank"], article_id=r["article_id"], title=r["title"], source=r["source"],
                   published_at=articles[r["article_id"]].published_at, url=r["url"],
                   passage=passages.get(r["article_id"]) or snippet(articles[r["article_id"]].content, PASSAGE_WORDS))
            for r in top
        ]
        fields = {
            "query": body.q, "method": body.method, "recency": body.recency,
            "ranking": "recency only" if body.recency else ("relevance + recency (RRF)" if e.recency else "relevance"),
            "sources": [s.number for s in sources], "search_ms": round(search_ms, 1), "results": top,
        }
        try:
            if e.llm_factory is None:
                raise LLMError("no language model is configured")
            return results, sources, fields, e.llm_factory(), None
        except LLMError as error:
            return results, sources, fields, None, str(error)

    def answer_fields(answer, started: float) -> dict:
        return {"answer": answer.text, "answered": answer.answered, "cited": answer.cited,
                "model": answer.model, "error": answer.error,
                "stale_note": answer.stale_note, "took_ms": round((time.perf_counter() - started) * 1000, 1)}

    def allow_ask(request: Request) -> None:
        """Count this question against the visitor's and the site's limits; 429 when one is reached."""
        if limiter is None:
            return
        try:
            limiter.check(client_ip(request.headers, request.client.host if request.client else None))
        except LimitReached as reached:
            raise HTTPException(429, str(reached)) from None

    def cacheable(answer) -> bool:
        return answer.text is not None and answer.error is None  # never keep a failure

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request):
        from sportsfinder.rag.answer import Answer, answer_question

        key = AnswerCache.key(body.q, body.method, body.recency)
        if cache is not None and (hit := cache.get(key)) is not None:
            return {**hit["fields"], **hit["answer"], "cached": True}
        allow_ask(request)
        started = time.perf_counter()
        results, sources, fields, llm, setup_error = prepare_ask(body)
        answer = answer_question(body.q, sources, llm) if llm else Answer(None, sources, error=setup_error)
        if cache is not None and cacheable(answer):
            cache.put(key, {"fields": fields, "answer": answer_fields(answer, started)})
        return {**fields, **answer_fields(answer, started), **freshness(body.q, results)}

    @app.post("/api/ask/stream")
    def ask_stream(body: AskRequest, request: Request):
        """The same answer as /api/ask, as one JSON object per line: results, then token..., done, fresh."""
        from sportsfinder.rag.answer import Answer, stream_answer

        key = AnswerCache.key(body.q, body.method, body.recency)
        hit = cache.get(key) if cache is not None else None
        if hit is None:
            allow_ask(request)  # before streaming, so a refusal is a plain 429
            started = time.perf_counter()
            results, sources, fields, llm, setup_error = prepare_ask(body)  # before streaming, so bad requests still get a 400

        def events():
            if hit is not None:  # a repeated question: replay the stored answer, no model call
                yield {"type": "results", **hit["fields"]}
                if hit["answer"]["answer"]:
                    yield {"type": "token", "text": hit["answer"]["answer"]}
                yield {"type": "done", **hit["answer"], "cached": True}
                yield {"type": "fresh", "fresh": [], "freshness": None}
                return
            yield {"type": "results", **fields}
            for part in stream_answer(body.q, sources, llm) if llm else [Answer(None, sources, error=setup_error)]:
                if isinstance(part, str):
                    yield {"type": "token", "text": part}
                else:
                    done = answer_fields(part, started)
                    if cache is not None and cacheable(part):
                        cache.put(key, {"fields": fields, "answer": done})
                    yield {"type": "done", **done}
            yield {"type": "fresh", **freshness(body.q, results)}  # last: it may spend seconds checking the sites

        return StreamingResponse((json.dumps(e, ensure_ascii=False) + "\n" for e in events()),
                                 media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})

    @app.get("/api/index/term/{word}")
    def term(word: str, limit: int = Query(10, ge=1, le=100)):
        e = engine()
        if e.tfidf is None:
            raise HTTPException(503, "TF-IDF index not loaded")
        from sportsfinder.indexing.inspect import term_info  # needs scikit-learn: local mode only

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

    # ---- blind hand-check of the relevance labels (evaluation/data/handcheck.csv) ----
    def handcheck_path() -> Path:
        path = engine().results_dir.parent / "data" / "handcheck.csv"
        if not path.exists():
            raise HTTPException(404, "evaluation/data/handcheck.csv not found; create it with evaluation/make_handcheck.py")
        return path

    @app.get("/api/handcheck")
    def handcheck():
        _, rows = read_handcheck(handcheck_path())
        # Claude's grades are deliberately not sent, so the check stays blind.
        return {"rows": [{**{k: r[k] for k in HANDCHECK_FIELDS}, "index": i,
                          "grade": int(r[GRADE_COLUMN]) if r[GRADE_COLUMN].strip() else None}
                         for i, r in enumerate(rows)]}

    @app.put("/api/handcheck/{index}")
    def grade(index: int, body: GradeRequest):
        if public:
            raise HTTPException(403, "Grades cannot be changed on the public site")
        path = handcheck_path()
        with handcheck_lock:
            fields, rows = read_handcheck(path)
            if not 0 <= index < len(rows):
                raise HTTPException(404, f"No row {index}; there are {len(rows)}")
            rows[index][GRADE_COLUMN] = "" if body.grade is None else str(body.grade)
            write_handcheck(path, fields, rows)
            graded = sum(1 for r in rows if r[GRADE_COLUMN].strip())
        return {"index": index, "grade": body.grade, "graded": graded, "total": len(rows)}

    @app.get("/api/handcheck/agreement")
    def handcheck_agreement():
        path = handcheck_path()
        _, rows = read_handcheck(path)
        missing = sum(1 for r in rows if not r[GRADE_COLUMN].strip())
        if missing:
            raise HTTPException(409, f"Grade all rows first: {missing} left. Seeing Claude's grades early would bias the rest.")
        import sys

        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from evaluation.agreement import compute

        return compute(path.parent.parent)  # the evaluation folder

    @app.get("/api/index/stats")
    def stats():
        e = engine()
        manifests = {}
        for method in ("tfidf", "bm25", "vector"):
            path = e.index_dir / method / "manifest.json"
            if path.exists():
                manifests[method] = json.loads(path.read_text(encoding="utf-8"))
        if e.stats is not None:  # TiDB-hosted search: counts come from the database
            counts = e.stats()
            manifests = {k: v for k, v in counts.items() if isinstance(v, dict)}
        body = {"methods": sorted(e.retrievers), "indexes": manifests,
                "loaded_at": e.loaded_at.isoformat(timespec="seconds")}
        if e.stats is not None:
            body["articles"] = counts.get("articles")
        if e.tfidf is not None:
            from sportsfinder.indexing.inspect import index_stats  # needs scikit-learn: local mode only

            body["tfidf"] = index_stats(e.tfidf)
        body["refresh"] = refresher.status() if refresher is not None else None
        body["topup"] = topup.status() if topup is not None else None
        body["ask_limits"] = limiter.status() if limiter is not None else None
        return body

    @app.get("/api/eval/results")
    def eval_results():
        e = engine()
        tables = {}
        for name in ("results", "by_type"):
            path = e.results_dir / "search" / f"{name}.csv"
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
        app.mount("/", NoCacheStaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


class NoCacheStaticFiles(StaticFiles):
    """The page's files, revalidated on every load so the browser never runs an old copy after an edit."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _default_app() -> FastAPI:
    """SEARCH_BACKEND=local (default): local index files, with crawling inside the app.
    SEARCH_BACKEND=tidb: search served by TiDB; crawling runs elsewhere (GitHub Actions)."""
    import os

    from dotenv import load_dotenv

    from sportsfinder.api.limits import public_mode

    load_dotenv(ENV_PATH, interpolate=False)
    public = public_mode()
    protections = {"public": public, "limiter": AskLimiter.from_env() if public else None,
                   "cache": AnswerCache.from_env() if public else None,
                   "rag_sources": int(os.getenv("ASK_PASSAGES", "").strip() or RAG_SOURCES)}
    if os.getenv("SEARCH_BACKEND", "local").strip().lower() == "tidb":
        return create_app(load_tidb_engine, **protections)

    from sportsfinder.api.freshness import TopUp
    from sportsfinder.api.scheduler import Refresher, update_indexes

    def update_soon() -> None:  # new articles found by a top-up: index them fully in the background
        threading.Thread(target=update_indexes, name="topup-update", daemon=True).start()

    return create_app(refresher=Refresher.from_env(), topup=TopUp.from_env(on_new=update_soon), **protections)


app = _default_app()
