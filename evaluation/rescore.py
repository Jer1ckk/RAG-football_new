"""Does the method ranking survive a change of judge?

    python evaluation/rescore.py [--trials 2000]

1. Swap: each judge's grades replace Claude's for the hand-check sample (about 10% of the labels).
2. Simulate: every label in the collection is redrawn from how that judge graded the articles Claude
   gave the same grade, many times, to see how often each method comes first.
Writes results/search/rescore.csv and never touches results.csv.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict

from agreement import GRADE_COLUMN, claude_grades
from common import DATA_DIR, METHODS, RESULTS_DIR, load_retrievers, read_jsonl
from metrics import average_precision, mean, ndcg_at_k, precision_at_k

K = 10
METRICS = {"P@10": precision_at_k, "MAP": lambda r, q, k: average_precision(r, q, k), "nDCG@10": ndcg_at_k}


def score(rankings: dict, qrels: dict) -> dict:
    return {m: {name: mean([f(ranking, qrels[q], K) for q, ranking in runs.items()]) for name, f in METRICS.items()}
            for m, runs in rankings.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=2000)
    trials = parser.parse_args().trials

    qrels = defaultdict(dict)
    for r in read_jsonl(DATA_DIR / "qrels.jsonl"):
        qrels[r["query_id"]][r["article_id"]] = r["grade"]
    queries = read_jsonl(DATA_DIR / "queries.jsonl")
    retrievers = load_retrievers()
    rankings = {m: {q["id"]: [h.article_id for h in retrievers[m].search(q["query"], K)] for q in queries}
                for m in METHODS}

    with open(DATA_DIR / "handcheck.csv", encoding="utf-8", newline="") as f:
        human = {(r["query_id"], int(r["article_id"])): int(r[GRADE_COLUMN]) for r in csv.DictReader(f)}
    second = {(r["query_id"], r["article_id"]): r["grade"] for r in read_jsonl(RESULTS_DIR / "grading" / "second_judge.jsonl")}
    claude = claude_grades()
    moved = {int(a): b for a, b in json.loads((DATA_DIR / "removed_duplicates.json").read_text()).items()}

    rows = []

    def add(test, judge, scores, wins=None):
        best = max(METHODS, key=lambda m: scores[m]["nDCG@10"])
        for m in METHODS:
            rows.append({"test": test, "judge": judge, "method": m, **{k: round(v, 4) for k, v in scores[m].items()},
                         "first_on_nDCG": round(wins[m] / trials, 4) if wins else int(m == best)})
            print(f"{test:9} {judge:7} {m:7} " + "  ".join(f"{k} {v:.3f}" for k, v in scores[m].items())
                  + f"  first {rows[-1]['first_on_nDCG']:.1%}", flush=True)

    add("original", "claude", score(rankings, qrels))
    for judge, grades in (("human", human), ("qwen", second)):
        swapped = {q: dict(v) for q, v in qrels.items()}
        replaced, missing = set(), 0
        for (q, a), g in grades.items():
            a = moved.get(a, a)
            if a not in swapped[q]:
                missing += 1
            else:
                # Copies of one story can both be in the sample; keep the higher grade.
                swapped[q][a] = max(g, swapped[q][a]) if (q, a) in replaced else g
                replaced.add((q, a))
        print(f"{judge}: {len(replaced)} labels replaced, {missing} not found")
        add("swap", judge, score(rankings, swapped))

        given = defaultdict(list)  # Claude's grade -> this judge's grades for the same articles
        for key, g in grades.items():
            given[claude[key]].append(g)
        rng, wins, total = random.Random(2026), Counter(), defaultdict(Counter)
        for _ in range(trials):
            # Resample the observed pairs too, because 102 articles only estimate the pattern roughly.
            pattern = {c: rng.choices(v, k=len(v)) for c, v in given.items()}
            drawn = {q: {a: rng.choice(pattern[g]) for a, g in v.items()} for q, v in qrels.items()}
            s = score(rankings, drawn)
            wins[max(METHODS, key=lambda m: s[m]["nDCG@10"])] += 1
            for m in METHODS:
                total[m].update(s[m])
        add("simulated", judge, {m: {k: total[m][k] / trials for k in METRICS} for m in METHODS}, wins)

    with open(RESULTS_DIR / "search" / "rescore.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
