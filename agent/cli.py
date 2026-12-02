import argparse
import dataclasses
import os
import sys

from .agent import run_agent
from .bootstrap import ensure_data
from .config import Config
from .llm import GroqLLM, LLMError


def _print_result(r):
    print()
    if r.status in ("ok", "declined"):
        print(("ANSWER: " if r.status == "ok" else "CANNOT ANSWER: ") + r.answer)
    else:
        print(f"NO ANSWER (status={r.status}). {r.error or ''}")
        if r.answer:
            print("Model said (unverified):", r.answer)
    if r.sql:
        print("\nSQL:\n  " + r.sql.strip().replace("\n", "\n  "))
        print(f"\nResult ({len(r.rows)} row(s) shown): {r.columns}")
        for row in r.rows[:5]:
            print("  ", row)
    t = r.tokens
    print(f"\nrun {r.run_id}: {r.steps} step(s), {t['total']} tokens (in {t['prompt']} / out {t['completion']}), {r.duration_s}s")
    print(f"log:  {r.log_path}\nread: python -m agent.trace {r.log_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Ask a question about the shop database.")
    p.add_argument("question", nargs="*", help="your question in plain English")
    p.add_argument("--model", help="override the model id")
    p.add_argument("--trace", action="store_true", help="print the full trace after the answer")
    p.add_argument("--ping", action="store_true", help="check the API key and model with one tiny call")
    p.add_argument("--rebuild-data", action="store_true", help="regenerate the dataset and database")
    args = p.parse_args(argv)

    cfg = Config()
    if args.model:
        cfg = dataclasses.replace(cfg, model=args.model)
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print("Set your key first:  export GROQ_API_KEY=gsk_...   (free at console.groq.com)", file=sys.stderr)
        return 2
    llm = GroqLLM(key, cfg.model, cfg.reasoning_effort, cfg.llm_timeout_s, cfg.llm_max_retries)

    if args.ping:
        try:
            r = llm.chat([{"role": "user", "content": "Reply with the single word: pong"}])
        except LLMError as e:
            print(f"FAILED: {e}", file=sys.stderr)
            return 1
        print(f"OK  model={r.model}  {r.latency_ms}ms  reply={r.content!r}  tokens={r.usage['total_tokens']}")
        return 0

    if not args.question:
        p.print_usage()
        return 2
    if ensure_data(cfg, args.rebuild_data):
        print("built local database (data/shop.db)")
    result = run_agent(" ".join(args.question), llm, cfg)
    _print_result(result)
    if args.trace:
        from .trace import load, render
        print("\n" + "=" * 70 + "\n" + render(load(result.log_path)))
    return 0 if result.status in ("ok", "declined") else 1


if __name__ == "__main__":
    sys.exit(main())
