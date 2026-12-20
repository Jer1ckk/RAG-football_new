"""Grade the hand-check sample with a second, independent AI (the local Ollama model).

    python evaluation/second_judge.py

The model gets the rubric and the same text as the human grader, and never sees other grades.
Writes results/grading/second_judge.jsonl (an interrupted run resumes) and prints agreement between all judges.
"""

import csv
import json
import os
import time

from agreement import GRADE_COLUMN, claude_grades, cohen_kappa, interpret
from common import DATA_DIR, EVAL_DIR, PROJECT_ROOT, RESULTS_DIR, read_jsonl

import httpx
from dotenv import load_dotenv

OUT = RESULTS_DIR / "grading" / "second_judge.jsonl"
SCHEMA = {"type": "object", "properties": {"grade": {"type": "integer", "enum": [0, 1, 2]}}, "required": ["grade"]}


def ask(client: httpx.Client, model: str, rubric: str, row: dict) -> int:
    user = (f"Query: {row['query']}\nInformation need: {row['information_need']}\n\n"
            f"Article title: {row['title']}\nArticle opening: {row['opening_text']}\n\n"
            'Grade this article for the information need. Reply as JSON: {"grade": 0, 1 or 2}')
    response = client.post("/api/chat", json={
        "model": model, "stream": False, "think": False, "format": SCHEMA,
        "options": {"temperature": 0, "seed": 1, "num_predict": 20, "num_ctx": 4096},
        "messages": [{"role": "system", "content": "You judge search results using this rubric.\n\n" + rubric},
                     {"role": "user", "content": user}]})
    response.raise_for_status()
    grade = json.loads(response.json()["message"]["content"])["grade"]
    if grade not in (0, 1, 2):
        raise ValueError(f"bad grade {grade!r}")
    return grade


def report(name: str, a: list[int], b: list[int]) -> None:
    def line(x, y):
        k = cohen_kappa(x, y)
        return f"{sum(i == j for i, j in zip(x, y)) / len(x):.1%}, kappa {k:.3f} ({interpret(k)})"

    print(f"{name:16} 0/1/2: {line(a, b)} | relevant or not: {line([int(g > 0) for g in a], [int(g > 0) for g in b])}")


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env", interpolate=False)
    model = os.getenv("LLM_MODEL", "").strip() or "qwen3:8b"
    url = os.getenv("OLLAMA_URL", "").strip() or "http://localhost:11434"
    rubric = (EVAL_DIR / "RUBRIC.md").read_text(encoding="utf-8")
    with open(DATA_DIR / "handcheck.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    done = {(r["query_id"], r["article_id"]): r["grade"] for r in (read_jsonl(OUT) if OUT.exists() else [])
            if r["model"] == model}
    started = time.perf_counter()
    with httpx.Client(base_url=url, timeout=120) as client, open(OUT, "a", encoding="utf-8") as out:
        for row in rows:
            key = (row["query_id"], int(row["article_id"]))
            if key not in done:
                done[key] = ask(client, model, rubric, row)
                out.write(json.dumps({"query_id": key[0], "article_id": key[1], "grade": done[key], "model": model}) + "\n")
                out.flush()
    print(f"{model}: {len(rows)} articles in {time.perf_counter() - started:.0f} s")

    claude = claude_grades()
    keys = [(r["query_id"], int(r["article_id"])) for r in rows if r[GRADE_COLUMN].strip()]
    human = [int(r[GRADE_COLUMN]) for r in rows if r[GRADE_COLUMN].strip()]
    first, second = [claude[k] for k in keys], [done[k] for k in keys]
    report("human-claude", human, first)
    report("human-second", human, second)
    report("claude-second", first, second)


if __name__ == "__main__":
    main()
