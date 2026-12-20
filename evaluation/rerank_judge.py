"""Settle hybrid vs reranking with one grader for every article in either top 10.

    python evaluation/rerank_judge.py      # after rerank_eval.py; resumes if interrupted

The pooled labels favour hybrid, because rerankers lift articles nobody graded. Here the local model
grades all top-10 articles blind (it is not told which run found them), so both sides are treated alike.
"""

import json
import random
import time
from collections import defaultdict

import httpx

from common import DATA_DIR, EVAL_DIR, RESULTS_DIR, read_jsonl
from metrics import mean, ndcg_at_k, precision_at_k
from second_judge import ask

RANKINGS = RESULTS_DIR / "reranker" / "rerank_rankings.json"
OUT = RESULTS_DIR / "reranker" / "rerank_judgments.jsonl"
RUNS = ("hybrid", "minilm@20", "minilm@50")
MODEL = "qwen3:8b"


def main() -> None:
    from sportsfinder.indexing import corpus

    rankings = {n: r for n, r in json.loads(RANKINGS.read_text()).items() if n in RUNS}
    queries = {q["id"]: q for q in read_jsonl(DATA_DIR / "queries.jsonl")}
    pairs = sorted({(q, a) for r in rankings.values() for q, ids in r.items() for a in ids})
    random.Random(2026).shuffle(pairs)
    connection = corpus.connect()
    try:
        articles = corpus.fetch_articles(connection, sorted({a for _, a in pairs}))
    finally:
        connection.close()
    grades = {(r["query_id"], r["article_id"]): r["grade"] for r in read_jsonl(OUT)} if OUT.exists() else {}
    rubric = (EVAL_DIR / "RUBRIC.md").read_text(encoding="utf-8").split("## Who judged")[0]
    started = time.perf_counter()
    with httpx.Client(base_url="http://localhost:11434", timeout=120) as client, open(OUT, "a", encoding="utf-8") as out:
        for q, a in pairs:
            if (q, a) in grades:
                continue
            x = articles[a]
            grades[q, a] = ask(client, MODEL, rubric, {
                "query": queries[q]["query"], "information_need": queries[q]["need"], "title": x.title,
                "opening_text": " ".join(x.content.split()[:180])})
            out.write(json.dumps({"query_id": q, "article_id": a, "grade": grades[q, a], "judge": MODEL}) + "\n")
            out.flush()
    print(f"{len(pairs)} pairs graded in {time.perf_counter() - started:.0f} s")

    qrels = defaultdict(dict)
    for q, a in pairs:
        qrels[q][a] = grades[q, a]
    per = {n: {q: ndcg_at_k(ids, qrels[q], 10) for q, ids in r.items()} for n, r in rankings.items()}
    for n, r in rankings.items():
        gains = [per[n][q] - per["hybrid"][q] for q in r]
        rng = random.Random(2026)
        boot = sorted(mean(rng.choices(gains, k=len(gains))) for _ in range(5000))
        types = {t: round(mean([per[n][q] for q in r if queries[q]["type"] == t]), 3) for t in sorted({q["type"] for q in queries.values()})}
        print(f"{n:10} P@10 {mean([precision_at_k(ids, qrels[q], 10) for q, ids in r.items()]):.3f}  "
              f"highly relevant@10 {mean([sum(qrels[q][a] == 2 for a in ids) / 10 for q, ids in r.items()]):.3f}  "
              f"nDCG@10 {mean(list(per[n].values())):.3f}  gain {mean(gains):+.3f} (95% {boot[125]:+.3f} to {boot[4875]:+.3f})  "
              f"better/worse {sum(g > 0.001 for g in gains)}/{sum(g < -0.001 for g in gains)}  {types}")


if __name__ == "__main__":
    main()
