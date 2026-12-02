"""Run the agent on every question in evals/questions.jsonl, in parallel, and score the results.

    python -m evals.run_evals                  # all questions, 1 worker by default
    python -m evals.run_evals --only q03,q05   # a subset
    python -m evals.run_evals --workers 3

Concurrency rules (why it is safe):
  * ONE run (one question) is sequential; only different questions run side by side.
  * Each worker opens its own SQLite connection and writes its own log file. Nothing mutable is shared.
  * The model client IS shared, but its only shared state is a rate-limit cooldown behind a lock:
    when one worker gets a 429, every worker waits.
  * The database is built once, before any worker starts.
"""

import argparse
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent.agent import run_agent
from agent.bootstrap import ensure_data
from agent.config import ROOT, Config
from agent.db import GuardedConnection
from agent.llm import GroqLLM

from .scoring import BIG, score

QUESTIONS = Path(__file__).parent / "questions.jsonl"


def load_questions(only=None):
    with open(QUESTIONS, encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    return [q for q in qs if not only or q["id"] in only]


def validate_ground_truth(cfg, questions):
    """Fail fast (before spending any model tokens) if a ground-truth query is broken."""
    gc = GuardedConnection(cfg.db_path, timeout_s=10)
    try:
        for q in questions:
            if q["gt_sql"]:
                gc.query(q["gt_sql"], BIG)
    finally:
        gc.close()


def run_one(q, llm, cfg):
    res = run_agent(q["question"], llm, cfg)
    sc = score(q, res, cfg.db_path)
    return {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "status": res.status,
        "passed": sc["passed"],
        "reasons": sc["reasons"],
        "sql_match": sc.get("sql_match"),
        "answer_ok": sc.get("answer_ok"),
        "answer": res.answer,
        "sql": res.sql,
        "steps": res.steps,
        "tokens": res.tokens["total"],
        "duration_s": res.duration_s,
        "run_id": res.run_id,
        "log": res.log_path,
    }


def summarize(rows):
    graded = [r for r in rows if r["passed"] is not None]
    passed = sum(1 for r in graded if r["passed"])
    lines = [
        f"\n{'id':4} {'category':13} {'result':7} {'status':10} {'steps':>5} {'tokens':>7} {'secs':>6}  question"
    ]
    for r in sorted(rows, key=lambda r: r["id"]):
        mark = {True: "PASS", False: "FAIL", None: "REVIEW"}[r["passed"]]
        lines.append(
            f"{r['id']:4} {r['category']:13} {mark:7} {r['status']:10} {r['steps']:>5} {r['tokens']:>7} {r['duration_s']:>6}  {r['question'][:52]}"
        )
    lines.append(
        f"\npassed {passed}/{len(graded)} graded ({len(rows) - len(graded)} need manual review)"
    )
    cats = {}
    for r in graded:
        c = cats.setdefault(r["category"], [0, 0])
        c[1] += 1
        c[0] += bool(r["passed"])
    lines.append(
        "by category: "
        + ", ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(cats.items()))
    )
    n = max(1, len(rows))
    lines.append(
        f"mean per run: {sum(r['steps'] for r in rows) / n:.1f} steps, {sum(r['tokens'] for r in rows) / n:.0f} tokens, "
        f"{sum(r['duration_s'] for r in rows) / n:.1f}s"
    )
    for r in rows:
        if r["passed"] is False:
            lines.append(
                f"\nFAILED {r['id']}: {'; '.join(r['reasons'])}\n  log: {r['log']}"
            )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="comma-separated question ids")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel questions (increase only if API limits allow)",
    )
    p.add_argument("--model")
    p.add_argument(
        "--out", help="results directory (default evals/results/<timestamp>)"
    )
    args = p.parse_args(argv)

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print("Set GROQ_API_KEY first.", file=sys.stderr)
        return 2
    cfg = Config()
    if args.model:
        cfg = dataclasses.replace(cfg, model=args.model)
    ensure_data(cfg)
    questions = load_questions(set(args.only.split(",")) if args.only else None)
    validate_ground_truth(cfg, questions)
    llm = GroqLLM(
        key, cfg.model, cfg.reasoning_effort, cfg.llm_timeout_s, cfg.llm_max_retries
    )

    out_dir = (
        Path(args.out)
        if args.out
        else ROOT / "evals" / "results" / time.strftime("%Y%m%d-%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, q, llm, cfg): q for q in questions}
        for fut in as_completed(futures):
            q = futures[fut]
            try:
                row = fut.result()
            except Exception as e:  # run_agent never raises, but do not lose the batch if something does
                row = {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "status": "harness_error",
                    "passed": False,
                    "reasons": [repr(e)],
                    "steps": 0,
                    "tokens": 0,
                    "duration_s": 0,
                    "log": "",
                }
            rows.append(row)
            print(
                f"  done {row['id']}: {'PASS' if row['passed'] else 'REVIEW' if row['passed'] is None else 'FAIL'}",
                flush=True,
            )
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(summarize(rows))
    print(
        f"\nwall time {time.monotonic() - t0:.0f}s   results: {out_dir / 'results.jsonl'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
