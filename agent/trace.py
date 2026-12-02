"""Print a run log as a readable story.   python -m agent.trace logs/<run>.jsonl   (or: latest)"""
import json
import sys
from pathlib import Path

from .config import Config


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _indent(text, n=12):
    return ("\n" + " " * n).join(str(text).splitlines())


def render(events, full_prompt=False) -> str:
    out = []
    for e in events:
        t, kind, step = f"+{e['t_ms'] / 1000:5.1f}s", e["event"], e.get("step")
        if kind == "run_start":
            out.append(f"RUN {e['run_id']}   model={e['model']}   tools={e['tools']}")
            out.append(f"{t} INPUT    {e['question']}" + (f"   ({e['redactions']} item(s) redacted)" if e["redactions"] else ""))
            if full_prompt:
                out.append("         SYSTEM PROMPT:\n            " + _indent(e["system_prompt"]))
        elif kind == "plan":
            out.append(f"{t} PLAN     ({e['source']})\n            {_indent(e['text'])}")
        elif kind == "llm_call":
            u = e["usage"]
            retries = f"   retries={len(e['retries'])}" if e["retries"] else ""
            out.append(f"{t} LLM #{step}   {e['latency_ms']}ms   tokens in={u['prompt_tokens']} out={u['completion_tokens']}"
                       f"   finish={e['finish_reason']}{retries}")
        elif kind == "tool_call":
            a = e["args"] if isinstance(e["args"], dict) else {"raw": e["args"]}
            status = "ok " if e["ok"] else "ERR"
            out.append(f"{t} TOOL #{step}  {e['tool']}  {status}  {e['duration_ms']}ms  {e['summary']}")
            if a.get("purpose"):
                out.append(f"            purpose: {a['purpose']}")
            if a.get("query"):
                out.append(f"            sql: {_indent(a['query'])}")
            if e["tool"] == "final_answer":
                out.append(f"            args: {json.dumps(a, ensure_ascii=False)}")
            else:
                out.append(f"            result: {e['result'][:400]}{' ...' if len(e['result']) > 400 else ''}")
        elif kind in ("llm_error", "nudge", "crash"):
            detail = e.get("message") or e.get("error") or f"model sent no tool call (nudge {e.get('count')})"
            out.append(f"{t} {kind.upper():8} {detail}")
        elif kind == "final":
            out.append(f"{t} ANSWER   [{e['status']}] {e['answer']}")
            if e["sql"]:
                out.append(f"            from {e['query_id']}: {_indent(e['sql'])}")
        elif kind == "run_end":
            tk = e["tokens"]
            out.append(f"{t} END      status={e['status']}  steps={e['steps']}  {e['duration_s']}s  "
                       f"tokens={tk['total']} (in {tk['prompt']} / out {tk['completion']})")
    return "\n".join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    target = argv[0]
    if target == "latest":
        logs = sorted(Config().log_dir.glob("*.jsonl"))
        if not logs:
            print("no logs yet")
            return 1
        target = logs[-1]
    print(render(load(Path(target)), full_prompt="--prompt" in argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
