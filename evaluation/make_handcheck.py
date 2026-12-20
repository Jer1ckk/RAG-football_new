"""Draw a random sample of judged pairs for a human to grade blind.

    python evaluation/make_handcheck.py [--n 102] [--seed 2026]

handcheck.csv deliberately omits Claude's grade so the human judgment is independent;
agreement.py compares the two afterwards.
"""

import argparse
import csv
import random

from common import DATA_DIR, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=102)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    pool = {(r["query_id"], r["article_id"]): r for r in read_jsonl(DATA_DIR / "pool.jsonl")}
    qrels = read_jsonl(DATA_DIR / "qrels.jsonl")
    sample = random.Random(args.seed).sample(qrels, args.n)
    sample.sort(key=lambda r: (r["query_id"], r["article_id"]))

    with open(DATA_DIR / "handcheck.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "article_id", "query", "information_need", "title", "opening_text",
                         "your_grade (0/1/2)"])
        for r in sample:
            p = pool[(r["query_id"], r["article_id"])]
            writer.writerow([r["query_id"], r["article_id"], p["query"], p["need"], p["title"],
                             " ".join(p["text"].split()[:80]), ""])
    print(f"Wrote {len(sample)} pairs to data/handcheck.csv")


if __name__ == "__main__":
    main()
