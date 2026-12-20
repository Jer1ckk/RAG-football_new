"""Does reranking the top hybrid results beat hybrid alone? Compared on the frozen test collection.

    python evaluation/rerank_eval.py

A reranker can lift articles nobody graded. Two nDCG@10 figures bracket the truth:
  nDCG@10          ungraded articles count as not relevant (a lower bound)
  nDCG@10 judged   ungraded articles are removed from the ranking first
Writes rerank.csv and rerank_rankings.json in results/reranker/; never touches results/search/results.csv.
"""

import csv
import json
import random
import time
from collections import defaultdict

from common import DATA_DIR, RESULTS_DIR, load_retrievers, read_jsonl
from metrics import average_precision, mean, ndcg_at_k, precision_at_k

K = 10
MODELS = {"minilm": "cross-encoder/ms-marco-MiniLM-L6-v2", "bge-base": "BAAI/bge-reranker-base"}
DEPTHS = (20, 50)


class Cached:
    """Returns precomputed results, so every reranker sees the same candidates and passages."""

    name = "hybrid"

    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k=10):
        return self.hits[query][:k]


def main() -> None:
    from sportsfinder.retrieval.rerank import CrossEncoderScorer, RerankRetriever

    qrels = defaultdict(dict)
    for r in read_jsonl(DATA_DIR / "qrels.jsonl"):
        qrels[r["query_id"]][r["article_id"]] = r["grade"]
    queries = read_jsonl(DATA_DIR / "queries.jsonl")
    retrievers = load_retrievers(["hybrid", "vector"])
    hybrid, vector = retrievers["hybrid"], retrievers["vector"].inner
    hits, texts, stage1 = {}, {}, []
    hybrid.search("warm up", 50)
    for q in queries:
        started = time.perf_counter()
        hits[q["query"]] = hybrid.search(q["query"], 50)
        stage1.append(time.perf_counter() - started)
        texts[q["query"]] = vector.best_passages(q["query"], [h.article_id for h in hits[q["query"]]])
    print(f"hybrid: {mean(stage1) * 1000:.0f} ms/query; passages found for "
          f"{sum(map(len, texts.values()))} of {sum(map(len, hits.values()))} candidates", flush=True)

    cached = Cached(hits)
    runs = {"hybrid": ({q["id"]: [h.article_id for h in hits[q["query"]]] for q in queries}, 0.0)}
    for short, model in MODELS.items():
        scorer = CrossEncoderScorer(model)
        scorer("warm up", ["text"] * 8)
        for depth in DEPTHS:
            reranker = RerankRetriever(cached, lambda q, ids: {i: texts[q][i] for i in ids if i in texts[q]}, scorer, depth)
            started = time.perf_counter()
            ranking = {q["id"]: [h.article_id for h in reranker.search(q["query"], 50)] for q in queries}
            runs[f"{short}@{depth}"] = (ranking, (time.perf_counter() - started) / len(queries) * 1000)

    rows, per_query = [], {}
    for name, (ranking, extra_ms) in runs.items():
        judged = {q: [a for a in r if a in qrels[q]] for q, r in ranking.items()}
        per_query[name] = {q: ndcg_at_k(judged[q], qrels[q], K) for q in ranking}
        row = {"run": name, "P@10": mean([precision_at_k(r, qrels[q], K) for q, r in ranking.items()]),
               "MAP": mean([average_precision(r, qrels[q], K) for q, r in ranking.items()]),
               "nDCG@10": mean([ndcg_at_k(r, qrels[q], K) for q, r in ranking.items()]),
               "nDCG@10 judged": mean(list(per_query[name].values())),
               "judged@10": mean([sum(a in qrels[q] for a in r[:K]) / K for q, r in ranking.items()]),
               "extra ms": extra_ms}
        for t in sorted({q["type"] for q in queries}):
            row[t] = mean([per_query[name][q["id"]] for q in queries if q["type"] == t])
        rng = random.Random(2026)
        gains = [per_query[name][q] - per_query["hybrid"][q] for q in ranking]
        boot = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(5000))
        row["gain low"], row["gain high"] = boot[125], boot[4875]
        rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        print(rows[-1], flush=True)
    with open(RESULTS_DIR / "reranker" / "rerank.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS_DIR / "reranker" / "rerank_rankings.json").write_text(
        json.dumps({n: {q: r[:K] for q, r in ranking.items()} for n, (ranking, _) in runs.items()}), encoding="utf-8")


if __name__ == "__main__":
    main()
