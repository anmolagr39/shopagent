"""Summarise every run log. This is how Phase 2 starts: look for patterns, then open the worst logs.

    python -m evals.log_stats [logs_dir]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from agent.config import Config


def _norm_sql(sql):
    return re.sub(r"\s+", " ", (sql or "").strip().rstrip(";")).lower()


def analyse(path):
    with open(path, encoding="utf-8") as f:
        ev = [json.loads(l) for l in f if l.strip()]
    start = next((e for e in ev if e["event"] == "run_start"), {})
    end = next((e for e in ev if e["event"] == "run_end"), {})
    tools = [e for e in ev if e["event"] == "tool_call" and e["tool"] == "run_sql"]
    llm = [e for e in ev if e["event"] == "llm_call"]
    sqls = [_norm_sql(e["args"].get("query")) for e in tools if isinstance(e["args"], dict)]
    dup = sum(c - 1 for c in Counter(s for s in sqls if s).values())
    return {
        "run_id": start.get("run_id", Path(path).stem), "question": start.get("question", "?"),
        "status": end.get("status", "incomplete"), "steps": end.get("steps", 0),
        "tokens": end.get("tokens", {"prompt": 0, "completion": 0, "total": 0}),
        "secs": end.get("duration_s", 0.0), "sql_calls": len(tools),
        "sql_errors": [e["summary"] for e in tools if not e["ok"]],
        "dup_sql": dup, "retries": sum(len(e["retries"]) for e in llm),
        "nudges": sum(1 for e in ev if e["event"] == "nudge"),
        "llm_errors": sum(1 for e in ev if e["event"] == "llm_error"),
        "llm_secs": sum(e["latency_ms"] for e in llm) / 1000,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    log_dir = Path(argv[0]) if argv else Config().log_dir
    runs = [analyse(p) for p in sorted(log_dir.glob("*.jsonl"))]
    if not runs:
        print(f"no logs in {log_dir}")
        return 1
    n = len(runs)
    pct = lambda k: f"{100 * k / n:.0f}%"
    print(f"{n} runs in {log_dir}\n")
    print("status:", dict(Counter(r["status"] for r in runs)))
    with_err = [r for r in runs if r["sql_errors"]]
    print(f"runs with >=1 SQL error:        {len(with_err)} ({pct(len(with_err))})")
    print(f"runs that repeated a query:     {sum(1 for r in runs if r['dup_sql'])}")
    print(f"runs that needed a nudge:       {sum(1 for r in runs if r['nudges'])}")
    print(f"runs with API retries/errors:   {sum(1 for r in runs if r['retries'] or r['llm_errors'])}")
    tp = sum(r["tokens"]["prompt"] for r in runs)
    tc = sum(r["tokens"]["completion"] for r in runs)
    print(f"tokens: mean {(tp + tc) / n:.0f}/run; prompt (input) is {100 * tp / max(1, tp + tc):.0f}% of the total")
    print(f"time:   mean {sum(r['secs'] for r in runs) / n:.1f}s/run; {100 * sum(r['llm_secs'] for r in runs) / max(1e-9, sum(r['secs'] for r in runs)):.0f}% of it waiting on the model")
    errs = Counter(re.sub(r"[`'\"].*?[`'\"]", "?", m)[:90] for r in runs for m in r["sql_errors"])
    if errs:
        print("\nmost common SQL errors:")
        for m, c in errs.most_common(5):
            print(f"  {c:3}x {m}")
    print(f"\n{'run':24} {'status':10} {'steps':>5} {'sql':>3} {'err':>3} {'dup':>3} {'tokens':>7} {'secs':>6}  question")
    for r in sorted(runs, key=lambda r: -r["tokens"]["total"])[:15]:
        print(f"{r['run_id']:24} {r['status']:10} {r['steps']:>5} {r['sql_calls']:>3} {len(r['sql_errors']):>3} {r['dup_sql']:>3} "
              f"{r['tokens']['total']:>7} {r['secs']:>6}  {r['question'][:45]}")
    print("\n(sorted by tokens; open a log with:  python -m agent.trace logs/<run>.jsonl)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
