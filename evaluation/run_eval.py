"""Evaluate every retrieval method on the frozen test collection.

    python evaluation/run_eval.py [--k 10]

Writes to results/search/: results.csv (one row per method), by_type.csv (nDCG@10 per query type),
per_query.csv, and results.md (tables for the report).

Variants: stemming off (TF-IDF, BM25) and the recency boost (BM25, hybrid). Variant runs can
return articles nobody judged; those count as not relevant, and the judged@k column shows how
much of each run was judged, so a low value means the score is a lower bound.
"""

import argparse
import csv
import time
from datetime import datetime

from common import DATA_DIR, METHODS, PROJECT_ROOT, RESULTS_DIR, load_retrievers, read_jsonl, snapshot_max_id
from metrics import average_precision, mean, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

RESULTS = RESULTS_DIR / "search"
VARIANT_DIR = PROJECT_ROOT / "indexes" / "eval"
# Recency is measured from the day the snapshot was frozen, so results are reproducible.
SNAPSHOT_NOW = datetime(2026, 11, 27)


def no_stem_variants() -> dict:
    """TF-IDF and BM25 built without stemming, cached under indexes/eval/."""
    from sportsfinder.indexing import corpus
    from sportsfinder.indexing.preprocess import Analyzer, document_text
    from sportsfinder.retrieval.bm25 import Bm25Retriever
    from sportsfinder.retrieval.tfidf import TfidfRetriever

    variants = {}
    for name, cls in [("tfidf-nostem", TfidfRetriever), ("bm25-nostem", Bm25Retriever)]:
        directory = VARIANT_DIR / name
        if not (directory / "manifest.json").exists():
            print(f"Building {name} ...", flush=True)
            connection = corpus.connect()
            try:
                docs = ((a.id, document_text(a.title, a.content))
                        for a in corpus.iter_articles(connection, max_id=snapshot_max_id()))
                cls.build(docs, Analyzer(stem=False)).save(directory)
            finally:
                connection.close()
        variants[name] = cls.load(directory)
    return variants


def recency_variants(base: dict) -> dict:
    from sportsfinder.retrieval.__main__ import published_lookup
    from sportsfinder.retrieval.recency import RecencyRetriever

    cache: dict[int, datetime | None] = {}

    def lookup(ids):
        missing = [i for i in ids if i not in cache]
        if missing:
            cache.update(published_lookup(missing))
        return {i: cache.get(i) for i in ids}

    return {f"{m}+recency": RecencyRetriever(base[m], lookup, now=lambda: SNAPSHOT_NOW) for m in ("bm25", "hybrid")}


def evaluate(name, retriever, queries, qrels, k):
    per_query, latencies = [], []
    for q in queries:
        judged = qrels.get(q["id"], {})
        started = time.perf_counter()
        ranking = [h.article_id for h in retriever.search(q["query"], k)]
        latencies.append((time.perf_counter() - started) * 1000)
        per_query.append({
            "method": name, "query_id": q["id"], "type": q["type"],
            f"P@5": precision_at_k(ranking, judged, 5),
            f"P@{k}": precision_at_k(ranking, judged, k),
            f"R@{k}": recall_at_k(ranking, judged, k),
            "AP": average_precision(ranking, judged, k),
            "RR": reciprocal_rank(ranking, judged, k),
            f"nDCG@{k}": ndcg_at_k(ranking, judged, k),
            f"judged@{k}": sum(a in judged for a in ranking[:k]) / k,
        })
    metric_names = [c for c in per_query[0] if c not in {"method", "query_id", "type"}]
    summary = {"method": name, **{("MAP" if m == "AP" else "MRR" if m == "RR" else m):
                                  mean([r[m] for r in per_query]) for m in metric_names}}
    summary["ms/query"] = mean(sorted(latencies)[1:])  # drop the slowest (first call warms caches)
    return summary, per_query


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({key: round(v, 4) if isinstance(v, float) else v for key, v in r.items()})


def markdown_table(rows, columns, fmt="{:.3f}"):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join(fmt.format(r[c]) if isinstance(r[c], float) else str(r[c]) for c in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--no-variants", action="store_true")
    args = parser.parse_args()
    k = args.k

    queries = read_jsonl(DATA_DIR / "queries.jsonl")
    qrels: dict[str, dict[int, int]] = {}
    for r in read_jsonl(DATA_DIR / "qrels.jsonl"):
        qrels.setdefault(r["query_id"], {})[r["article_id"]] = r["grade"]

    retrievers = load_retrievers()
    runs = {m: retrievers[m] for m in METHODS}
    if not args.no_variants:
        runs.update(no_stem_variants())
        runs.update(recency_variants(retrievers))

    summaries, per_query = [], []
    for name, retriever in runs.items():
        summary, rows = evaluate(name, retriever, queries, qrels, k)
        summaries.append(summary)
        per_query.extend(rows)
        print(f"{name:<16} nDCG@{k} {summary[f'nDCG@{k}']:.3f}  MAP {summary['MAP']:.3f}  "
              f"P@{k} {summary[f'P@{k}']:.3f}  judged {summary[f'judged@{k}']:.2f}", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "results.csv", summaries)
    write_csv(RESULTS / "per_query.csv", per_query)

    types = sorted({q["type"] for q in queries})
    by_type = []
    for name in runs:
        row = {"method": name}
        for t in types:
            row[t] = mean([r[f"nDCG@{k}"] for r in per_query if r["method"] == name and r["type"] == t])
        by_type.append(row)
    write_csv(RESULTS / "by_type.csv", by_type)

    columns = ["method", "P@5", f"P@{k}", f"R@{k}", "MAP", "MRR", f"nDCG@{k}", f"judged@{k}", "ms/query"]
    counts = {t: sum(q["type"] == t for q in queries) for t in types}
    report = [
        f"# Evaluation results\n",
        f"{len(queries)} queries, {sum(len(v) for v in qrels.values())} graded judgments, cutoff k = {k}, "
        f"corpus snapshot up to article id {snapshot_max_id()}. MAP and R@{k} count only relevant articles "
        f"found in the pool. Unjudged articles count as not relevant (see judged@{k}).\n",
        "## All methods\n", markdown_table(summaries, columns).replace("| ms/query |", "| ms/query |"), "",
        f"## nDCG@{k} by query type\n",
        markdown_table(by_type, ["method", *types]).replace(
            "| " + " | ".join(["method", *types]) + " |",
            "| " + " | ".join(["method", *[f"{t} ({counts[t]})" for t in types]]) + " |"),
    ]
    (RESULTS / "results.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nWrote {RESULTS}/results.md, results.csv, by_type.csv, per_query.csv")


if __name__ == "__main__":
    main()
