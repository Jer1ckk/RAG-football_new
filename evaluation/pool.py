"""Pool the top results of every method for every query, for relevance judging.

    python evaluation/pool.py [--depth 10]

Writes evaluation/data/pool.jsonl: one row per (query, article) with the text a judge needs.
Existing grades in qrels.jsonl are kept, so only new pairs need judging.
"""

import argparse

from common import DATA_DIR, METHODS, load_retrievers, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=10)
    args = parser.parse_args()

    from sportsfinder.indexing import corpus

    queries = read_jsonl(DATA_DIR / "queries.jsonl")
    retrievers = load_retrievers()
    qrels_path = DATA_DIR / "qrels.jsonl"
    judged = {(r["query_id"], r["article_id"]) for r in read_jsonl(qrels_path)} if qrels_path.exists() else set()

    pool: dict[tuple[str, int], set[str]] = {}
    for q in queries:
        for method in METHODS:
            for hit in retrievers[method].search(q["query"], args.depth):
                pool.setdefault((q["id"], hit.article_id), set()).add(method)

    connection = corpus.connect()
    try:
        articles = corpus.fetch_articles(connection, sorted({a for _, a in pool}))
    finally:
        connection.close()

    by_id = {q["id"]: q for q in queries}
    rows = []
    for (query_id, article_id), methods in sorted(pool.items()):
        a = articles[article_id]
        rows.append({
            "query_id": query_id,
            "query": by_id[query_id]["query"],
            "need": by_id[query_id]["need"],
            "article_id": article_id,
            "title": a.title,
            "date": a.published_at.date().isoformat() if a.published_at else None,
            "text": " ".join(a.content.split()[:180]),
            "found_by": sorted(methods),
            "judged": (query_id, article_id) in judged,
        })
    write_jsonl(DATA_DIR / "pool.jsonl", rows)
    new = sum(not r["judged"] for r in rows)
    print(f"{len(rows)} pairs pooled from {len(queries)} queries ({len(rows) / len(queries):.1f} per query); "
          f"{new} need judging")


if __name__ == "__main__":
    main()
