# Shop SQL Agent

**Outcome (stated before building, and checkable):** given a plain-English question about a shop's
database, the agent returns a short answer **plus the exact SQL that produced it**, such that
(a) re-running that SQL returns the numbers the answer states, and (b) no customer name, email,
phone or address is ever shown to the model or written to a log. Questions the data cannot answer
are declined, not guessed.

## Run it (3 commands)

Needs Python 3.11+ and nothing else (no packages to install).

```bash
git clone <this-repo> && cd shop-sql-agent
export GROQ_API_KEY=gsk_...            # free key: console.groq.com
python run.py "Which product category made the most revenue in 2026?"
```

The first run builds the local database (about a second). You get the answer, the SQL, a result
preview, and the cost of the run (steps, tokens, seconds) plus the path of the run's log.
Add `--trace` to print the whole story of the run, or read any log later with
`python -m agent.trace logs/<run>.jsonl`. `python run.py --ping` checks your key and model with one tiny call.

## How it works

```
question ──► redact PII ──► model ◄──────────────┐
                              │ tool call         │ tool result (max 30 rows)
                              ▼                   │
                  run_sql(purpose, query) ─► read-only SQLite (guarded) ─┘
                              │
                  final_answer(answer, query_id) ─► answer + the SQL behind it
```

* **Data:** a synthetic online shop (600 customers, 41 products, ~2,200 orders, ~3,800 order lines),
  generated deterministically by `data/generate.py`. The raw customer file contains fake names,
  emails, phones and addresses so the privacy design protects something real.
* **Retrieval:** the model gets a schema card (built from the live database plus `agent/dictionary.py`:
  column meanings, exact allowed values, business rules such as "revenue excludes cancelled orders")
  and one tool, `run_sql`, to fetch rows. It finishes with `final_answer`, citing the `query_id` of the
  query it used, so the SQL we return is provably one that ran.
* **Limits:** 8 model calls, 60k tokens, 5 s per query, 30 rows / 6,000 characters per result.

## Privacy

| Layer | What it does |
|---|---|
| 1. Data minimisation (main control) | The agent's database is built from an **allow-list** of columns (`agent/privacy.py`). Name, email, phone, street and pincode are never copied in, so no SQL can reach them. |
| 2. Query guard | Read-only file mode + SQLite authorizer: only `SELECT`; also refuses any column named like personal data. One statement per call, 5 s timeout. |
| 3. Redaction | Emails and phone numbers in the question are replaced before the model sees them; every string written to a log is redacted too (best-effort regex, a safety net, not the main control). |

Raw personal data lives only in `data/raw/` (git-ignored) and is read only by `build_agent_db`.
Logs stay in `logs/` (git-ignored). Customers are identified by `customer_id` only.

## Concurrency

* One run is strictly sequential: each model call needs the previous tool result.
* The eval runner runs different questions in parallel (`--workers`, default 1 to stay within common API
  rate limits). Each worker has its own read-only DB connection and its own log file. The only shared object
  is the model client, whose rate-limit cooldown sits behind a lock: when one worker gets a 429, all workers wait.

## Logs

Every run writes `logs/<run_id>.jsonl`, one event per line: `run_start` (input, system prompt, config),
`llm_call` (latency, tokens, retries), `plan`, `tool_call` (arguments, exact result the model saw, duration),
`final`, `run_end` (status, steps, total tokens, total seconds). `python -m agent.trace <file>` turns one into a story.

## Phase 2 workflow: evaluate, read the logs, improve

```bash
python -m evals.run_evals                      # 30 questions, 1 at a time -> evals/results/<time>/results.jsonl
python -m evals.log_stats                      # patterns across all logs: errors, repeats, tokens, time
python -m agent.trace logs/<run>.jsonl         # read a single run closely
# ...fix something, then:
python -m evals.run_evals --out evals/results/after
python -m evals.compare_runs evals/results/<before>/results.jsonl evals/results/after/results.jsonl
```

Scoring compares what the agent's SQL **returns** with a ground-truth SQL (not the SQL text), and checks
that the answer text states the number. Two questions (`q24`, `q25`) are deliberately open-ended and are
marked REVIEW: read their logs by hand. Increase `--workers` only if your model's rate limits allow it
(see Console -> Limits for your model's limits).

## Tests (offline, no key needed)

```bash
python -m unittest discover -s tests -t .
```

They use a scripted fake model, so they check the loop, guards, retries, logging, scoring and the parallel
runner without any network.

## Layout

```
run.py                 CLI entry point            agent/agent.py     the loop
agent/llm.py           model client + retries     agent/tools.py     run_sql, final_answer
agent/db.py            DB build + guarded access  agent/privacy.py   allow-list, guard, redaction
agent/dictionary.py    meaning of the data        agent/trace.py     log -> readable story
data/generate.py       synthetic data             evals/             questions, runner, scoring, log stats
```

## Known limits

* One SQL query must be able to produce the answer (the model is told to combine with joins/CTEs).
* Revenue-style questions depend on the business rules in `agent/dictionary.py`; a different rule means editing that file.
* Redaction is regex-based: it will not catch a name typed into a question. Layer 1 is what keeps stored personal data out.
