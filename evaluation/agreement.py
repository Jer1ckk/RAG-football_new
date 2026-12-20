"""Compare the human grades in handcheck.csv with Claude's grades in qrels.jsonl.

    python evaluation/agreement.py

Reports exact agreement, agreement on relevant vs not relevant, and Cohen's kappa
(agreement corrected for chance) on both scales.
"""

import csv
from collections import Counter

try:
    from common import EVAL_DIR, read_jsonl
except ModuleNotFoundError:  # imported as evaluation.agreement (tests)
    from evaluation.common import EVAL_DIR, read_jsonl


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in set(a) | set(b)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def interpret(kappa: float) -> str:  # Landis & Koch (1977)
    for limit, label in [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if kappa <= limit:
            return label
    return "almost perfect"


GRADE_COLUMN = "your_grade (0/1/2)"


def claude_grades(eval_dir=EVAL_DIR) -> dict:
    # The sample was drawn before duplicate removal remapped some ids, so compare with those labels.
    path = eval_dir / "data" / "qrels_before_dedup.jsonl"
    path = path if path.exists() else eval_dir / "data" / "qrels.jsonl"
    return {(r["query_id"], r["article_id"]): r["grade"] for r in read_jsonl(path)}


def compute(eval_dir=EVAL_DIR) -> dict:
    """Agreement between handcheck.csv and Claude's grades; also writes results/grading/agreement.txt."""
    claude = claude_grades(eval_dir)
    human, machine, disagreements = [], [], []
    with open(eval_dir / "data" / "handcheck.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = row[GRADE_COLUMN].strip()
            if value == "":
                continue
            if value not in {"0", "1", "2"}:
                raise ValueError(f"{row['query_id']} {row['article_id']}: grade must be 0, 1 or 2, not {value!r}")
            key = (row["query_id"], int(row["article_id"]))
            human.append(int(value))
            machine.append(claude[key])
            if int(value) != claude[key]:
                disagreements.append((key, int(value), claude[key], row["title"][:70]))

    if not human:
        raise ValueError("No grades yet: fill in the last column of evaluation/data/handcheck.csv.")
    n = len(human)
    exact = sum(h == m for h, m in zip(human, machine)) / n
    binary_h, binary_m = [int(g > 0) for g in human], [int(g > 0) for g in machine]
    binary = sum(h == m for h, m in zip(binary_h, binary_m)) / n
    k3, k2 = cohen_kappa(human, machine), cohen_kappa(binary_h, binary_m)
    lines = [
        f"Graded pairs: {n}",
        f"Exact agreement (0/1/2):            {exact:.1%}   Cohen's kappa {k3:.3f} ({interpret(k3)})",
        f"Relevant vs not relevant (0 vs 1-2): {binary:.1%}   Cohen's kappa {k2:.3f} ({interpret(k2)})",
        f"Disagreements: {len(disagreements)}",
    ]
    lines += [f"  {q} {a}: you {h}, Claude {c}  {t}" for (q, a), h, c, t in disagreements]
    text = "\n".join(lines)
    out = eval_dir / "results" / "grading" / "agreement.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    return {"graded": n, "exact": exact, "kappa": k3, "kappa_label": interpret(k3),
            "binary": binary, "binary_kappa": k2, "binary_kappa_label": interpret(k2),
            "disagreements": [{"query_id": q, "article_id": a, "you": h, "claude": c, "title": t}
                              for (q, a), h, c, t in disagreements],
            "text": text}


def main() -> None:
    try:
        print(compute()["text"])
    except ValueError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
