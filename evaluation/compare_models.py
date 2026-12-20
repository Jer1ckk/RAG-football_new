"""Compare answer-writing models on the same questions with exactly the same retrieved articles.

    python evaluation/compare_models.py prepare                  # retrieve once, save the prompts
    python evaluation/compare_models.py run --model qwen3:8b     # resumes if interrupted
    python evaluation/compare_models.py report

Correct = the answer contains the expected fact from the source article (pattern match). Only questions whose
passages contain that fact count, because no model can answer the rest. The misses were read by hand, and
rag_questions_review.json corrects the questions where the pattern was wrong, for every model alike.
Speed uses only answers written at full GPU clock, because the card slowed down during part of one run.
"""

import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

from common import EVAL_DIR, read_jsonl, write_jsonl

QUESTIONS = EVAL_DIR / "rag_questions_100.jsonl"
PROMPTS = EVAL_DIR / "results" / "model_prompts.jsonl"
REVIEW = EVAL_DIR / "rag_questions_review.json"
FULL_CLOCK_MHZ = 1500
REFUSAL = "do not answer this question"
OPTIONS = {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 600}


def out_path(model: str) -> Path:
    return EVAL_DIR / "results" / f"model_{re.sub(r'[^a-zA-Z0-9.]+', '-', model)}.jsonl"


def contains(text: str, groups: list[list[str]]) -> bool:
    text = re.sub("[‐-―−]", "-", text)
    def hit(p):
        return re.search(r"(?<!\w)(?<!\d[.,-])" + p + (r"(?![\d-])" if p[-1].isdigit() else ""), text, re.IGNORECASE)
    return all(any(hit(p) for p in group) for group in groups)


def gpu_mhz() -> int | None:
    """Current GPU clock: a card that drops to a low-power state makes timings useless for comparison."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def prepare() -> None:
    from fastapi.testclient import TestClient
    from sportsfinder.api.app import create_app, load_engine

    captured = []

    class Capture:  # stands in for the model and keeps the prompt the app would send
        name = "capture"

        def complete(self, messages):
            captured.append([{"role": m.role, "content": m.content} for m in messages])
            return "ok"

    engine = load_engine()
    engine.llm_factory, engine.version = Capture, None
    rows = []
    with TestClient(create_app(lambda: engine)) as client:
        for q in read_jsonl(QUESTIONS):
            captured.clear()
            data = client.post("/api/ask", json={"q": q["q"]}).json()
            user = captured[0][1]["content"]
            passages = user.rsplit("\n\nQuestion (asked on", 1)[0]
            rows.append({**q, "messages": captured[0], "source_ids": [r["article_id"] for r in data["results"]],
                         "fact_in_passages": contains(passages, q["expected"]) if q["expected"] else None})
    write_jsonl(PROMPTS, rows)
    facts = [r for r in rows if r["expected"]]
    print(f"{len(rows)} prompts; source article retrieved for {sum(r['source_id'] in r['source_ids'] for r in facts)}"
          f"/{len(facts)}, fact present in passages for {sum(r['fact_in_passages'] for r in facts)}/{len(facts)}")


def run(model: str, url: str) -> None:
    import httpx

    path = out_path(model)
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    with httpx.Client(base_url=url, timeout=300) as client, open(path, "a", encoding="utf-8") as out:
        def chat(messages, **options):
            response = client.post("/api/chat", json={"model": model, "messages": messages, "stream": False,
                                                      "think": False, "options": {**OPTIONS, **options}})
            response.raise_for_status()
            return response.json()

        chat([{"role": "user", "content": "Say ok."}], num_predict=5)  # load the model before timing
        loaded = next(m for m in client.get("/api/ps").json()["models"] if m["name"] == model)
        started = time.perf_counter()
        for p in read_jsonl(PROMPTS):
            if p["id"] in done:
                continue
            d = chat(p["messages"])
            out.write(json.dumps({
                "id": p["id"], "answer": re.sub(r"<think>.*?</think>", "", d["message"]["content"], flags=re.DOTALL).strip(),
                "seconds": round((d["total_duration"] - d.get("load_duration", 0)) / 1e9, 2),
                "first_word_seconds": round(d.get("prompt_eval_duration", 0) / 1e9, 2),
                "prompt_tokens": d.get("prompt_eval_count"), "tokens": d["eval_count"],
                "tokens_per_second": round(d["eval_count"] / (d["eval_duration"] / 1e9), 1),
                "cut_off": d.get("done_reason") == "length", "thinking": len(d["message"].get("thinking") or ""),
                "gpu_mhz": gpu_mhz(), "vram_gb": round(loaded["size_vram"] / 1e9, 2), "size_gb": round(loaded["size"] / 1e9, 2),
            }, ensure_ascii=False) + "\n")
            out.flush()
    print(f"{model}: finished in {time.perf_counter() - started:.0f} s")


def report() -> None:
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    prompts = {p["id"]: {**p, **review.get(p["id"], {})} for p in read_jsonl(PROMPTS)}
    summary = {}
    for path in sorted((EVAL_DIR / "results").glob("model_*.jsonl")):
        if path == PROMPTS:
            continue
        rows = [{**prompts[r["id"]], **r} for r in read_jsonl(path)]
        for r in rows:
            r["refused"] = REFUSAL in r["answer"].lower()
            r["correct"] = bool(r["expected"]) and contains(r["answer"], r["expected"])
        findable = [r for r in rows if r["fact_in_passages"]]
        answerable, not_answerable = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
        missing = [r for r in rows if r["fact_in_passages"] is False]
        sentences = [s for r in rows if not r["refused"] for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", r["answer"]) if s.strip()]
        bad = sum(int(n) > len(r["source_ids"]) or int(n) < 1 for r in rows for c in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", r["answer"]) for n in c.split(","))
        timed = [r for r in rows if (r.get("gpu_mhz") or 0) >= FULL_CLOCK_MHZ] if any("gpu_mhz" in r for r in rows) else rows
        summary[path.stem.removeprefix("model_")] = {
            "questions": len(rows), "correct when fact was retrieved": f"{sum(r['correct'] for r in findable)}/{len(findable)}",
            "wrongly refused": f"{sum(r['refused'] and not r['correct'] for r in findable)}/{len(findable)}",
            "wrong answer given": f"{sum(not r['refused'] and not r['correct'] for r in findable)}/{len(findable)}",
            "right answer, then says it has none": sum(r["refused"] and r["correct"] for r in findable),
            "refused unanswerable": f"{sum(r['refused'] for r in not_answerable)}/{len(not_answerable)}",
            "answered although fact was not retrieved": f"{sum(not r['refused'] for r in missing)}/{len(missing)}",
            "answered, all answerable": f"{sum(not r['refused'] for r in answerable)}/{len(answerable)}",
            "sentences without citation": f"{sum(not re.search(r'\[\d', s) for s in sentences)}/{len(sentences)}",
            "citations to missing sources": bad,
            "answers timed": len(timed),
            "median seconds": statistics.median(r["seconds"] for r in timed),
            "slowest seconds": max(r["seconds"] for r in timed),
            "median first word": statistics.median(r["first_word_seconds"] for r in timed),
            "tokens/second": round(statistics.median(r["tokens_per_second"] for r in timed), 1),
            "median tokens": statistics.median(r["tokens"] for r in rows), "max prompt tokens": max(r["prompt_tokens"] for r in rows),
            "cut off": sum(r["cut_off"] for r in rows), "used thinking": sum(r["thinking"] > 0 for r in rows),
            "vram GB": rows[0]["vram_gb"], "size GB": rows[0]["size_gb"],
        }
    (EVAL_DIR / "results" / "model_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "report"])
    parser.add_argument("--model")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()
    {"prepare": prepare, "report": report, "run": lambda: run(args.model, args.url)}[args.command]()
