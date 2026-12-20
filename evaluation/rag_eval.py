"""Run the RAG test questions through a running API and save answers for grading.

Usage (API running on --url):
    python evaluation/rag_eval.py --label baseline
Writes evaluation/results/models/rag_<label>.jsonl and prints a summary. Faithfulness
(is every sentence supported by its cited passage?) is graded by hand afterwards
in the 'faithful' field: fill in true/false.
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REFUSAL = "do not answer this question"


def ask(url: str, question: str) -> dict:
    request = urllib.request.Request(f"{url}/api/ask", json.dumps({"q": question}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()

    questions = [json.loads(line) for line in (EVAL_DIR / "data" / "rag_questions.jsonl").open()]
    rows = []
    for item in questions:
        data = ask(args.url, item["q"])
        answer = data["answer"] or ""
        refused = REFUSAL in answer.lower()
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
        uncited = [s for s in sentences if not re.search(r"\[\d+\]", s)] if not refused else []
        rows.append({
            "id": item["id"], "q": item["q"], "answerable": item["answerable"],
            "answer": data["answer"], "error": data["error"], "model": data["model"],
            "refused": refused, "correct_behaviour": refused != item["answerable"],
            "cited": [{"n": n, "title": data["results"][n - 1]["title"]} for n in data["cited"]],
            "sources_given": len(data["sources"]), "uncited_sentences": len(uncited),
            "seconds": round(data["took_ms"] / 1000, 1), "faithful": None,
        })
        print(f"{item['id']} {'refused ' if refused else 'answered'} {rows[-1]['seconds']:>5}s  {item['q']}")

    out = EVAL_DIR / "results" / "models" / f"rag_{args.label}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    answerable = [r for r in rows if r["answerable"]]
    print(f"\n{args.label}: answered {sum(not r['refused'] for r in answerable)}/{len(answerable)} answerable, "
          f"refused {sum(r['refused'] for r in rows if not r['answerable'])}/{len(rows) - len(answerable)} unanswerable, "
          f"uncited sentences {sum(r['uncited_sentences'] for r in rows)}, "
          f"avg {sum(r['seconds'] for r in rows) / len(rows):.1f}s -> {out.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
