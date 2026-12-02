# Shop SQL Agent — Design Decisions and Phase 2 Debug Record

## Goal and success criteria

The agent answers shop-data questions with a short response and the exact SQL that produced it. A result is only presented as verified when `final_answer` cites a query ID that actually ran. It must decline questions the database cannot answer. Evaluation compares SQL results with ground-truth SQL results and checks whether the answer states the resulting value; it does not require identical SQL text.

## Privacy: what is seen, logged, and kept local

**Chosen controls.** The agent database is built from an explicit column allow-list. Customer names, emails, phone numbers, streets, and pincodes are not copied from the raw CSVs into the database the model can query. A SQLite authorizer separately permits only reads and blocks sensitive column names, writes, DDL, `ATTACH`, and unsafe functions. Questions and every value written to logs pass through email/phone redaction as a final safety net.

**What the model sees.** The system prompt contains the table/column schema, allowed values, data coverage, business rules, and relative-date guidance—not the whole database. The model also receives the redacted question and the result of each query, capped at 30 rows and 6,000 characters. It proposes SQL; the guarded local connection executes it.

**What logs keep.** Each local JSONL run log records the redacted question, system prompt, model/config, model response and reasoning, token/latency/retry details, SQL arguments, the exact result shown to the model, final answer/status, and run totals. `RunLogger` redacts strings before writing. Logs are local under `logs/` and git-ignored.

**What stays local and limits.** Raw source files (including their synthetic PII fields), the local database, and the log files are not sent as files to the model provider. Only the schema, redacted question, and selected query results are sent. The API key is not placed in prompts or logs, but is transmitted to Groq in the HTTPS authorization header. Regex redaction does not recognize names typed into a question, so users should not submit real personal data. Small-group aggregates can also reveal information; the controls reduce exposure but do not make arbitrary sensitive-data analysis safe.

**Rejected:** copying all raw columns and masking after the query (data cannot be recalled once sent); relying on a deny-list (new fields would be exposed by default); relying on regex alone (it misses names); and querying raw tables through a supposedly safe view (a query mistake could expose excluded columns). The allow-list is the primary boundary, with the authorizer and redaction as separate defense layers.

## Concurrency

**Chosen:** one question/run is sequential: model call → tool → tool result → next model call. Eval questions may run in a `ThreadPoolExecutor`; the default is one worker to reduce rate-limit bursts. Each run has its own read-only SQLite connection and JSONL log. The shared model client only shares its rate-limit cooldown, protected by a lock; the database is built before workers start.

**Rejected:** parallelizing steps within one question because each step depends on the preceding result; unbounded workers because the logs show repeated Groq 429 token-per-minute retries; a shared SQLite connection because independent worker connections are simpler and safer; and a shared log file because concurrent writes could interleave. More workers are an explicit opt-in when provider limits permit.

## Design choices

### Model and client

**Chosen:** Groq's OpenAI-compatible chat-completions API with GPT-OSS. The configured default is `openai/gpt-oss-20b`; the cited live traces used `openai/gpt-oss-120b`. The model is configurable. Temperature is zero for repeatable runs, and the small client uses Python's standard library rather than adding an SDK dependency.

**Rejected:** tying the agent to one model ID or adding another provider SDK for this four-table task. A thin client keeps provider/model changes localized; it does not remove provider rate limits. The run logs show that TPM limits and tool-call behavior are real operational constraints, not something the prompt alone can solve.

### Tools and retrieval

**Chosen:** `run_sql(purpose, query)` executes one read-only SQLite `SELECT`; its result includes a per-run query ID. `final_answer(answerable, answer, query_id)` either declines or cites that ID. After a successful query, the agent offers only `final_answer`; if SQL itself errors, `run_sql` remains available for repair. Duplicate exact SQL is served from a per-run cache rather than executed again.

Retrieval uses a schema card generated from the live database plus a small hand-maintained dictionary for meanings, enum values, and business rules. Query results are trimmed to the configured row/character budgets. The database stays local and is accessed through the read-only guard.

**Rejected:** making the model repeat SQL in its answer (copy errors can break provenance); separate schema-fetch tools (extra round trips when the schema is small); and vector search over documentation (unnecessary for four relational tables). The one-query answer contract avoids uncontrolled exploration; explicit relative-date bounds help the model form that query directly.

### Error handling and limits

**Chosen:** SQL/guard errors are returned as tool results so the model can repair the query. The API client honors `Retry-After` for 429s with a cooldown shared across eval workers, backs off on network/5xx errors, and fails fast for authentication and daily-quota errors. Malformed tool calls are logged and retried within the loop limits. A stalled model after successful retrieval is **not** allowed to turn arbitrary rows into an `ok` answer: the agent records `query_unanswered`, returns `no_tool_call`, and preserves the SQL/result for inspection.

Limits are 8 model steps, 60,000 total tokens, a 5-second SQL timeout, 30 model-visible rows, and 6,000 result characters. Every run writes a final `run_end`; crashes record a traceback.

**Rejected:** retrying a failed final response indefinitely (it spends tokens without resolving a missing/invalid tool call); silently converting query rows to prose (as Phase 2 exposed, a valid retrieval may still answer the wrong question); and removing limits (a bad query or model loop could consume unbounded time/tokens).

### Tests and evaluation

**Chosen:** 59 offline unit tests use a scripted model to cover the loop, SQL/privacy guards, retries, logging/redaction, scoring, eval concurrency, relative-date context, duplicate queries, and the no-false-success path. The eval suite validates its ground-truth SQL before spending model tokens and compares returned values, not SQL spelling. Two intentionally open-ended questions require manual review.

**Rejected:** an LLM judge as the primary score (non-deterministic and costly) and exact-SQL matching (many different queries can be correct). Offline tests are deterministic, but do not prove live provider behavior; live runs must still be checked in their logs/results.

## Phase 2 debug trail: false success on a relative-date question

**Symptom.** Run `20261203-001057-9ed86b` asked “What was revenue last month?” but finished `ok` with `max_date: 2026-11-30.` as its answer. That is a date anchor, not revenue.

**Hypothesis and evidence.** The model needed the latest order date to interpret “last month,” then attempted to continue retrieval. The agent’s first fallback implementation incorrectly treated any successful query as a completed answer. The JSONL lines confirm the path:

- **L2 `llm_call`:** reasoning says it needs to determine the latest order date and “query max(order_date).”
- **L4 `tool_call`:** `SELECT MAX(order_date) AS max_date FROM orders;` correctly returns `2026-11-30` as `q1`; the data value itself was not wrong.
- **L5 `llm_error`:** Groq says it “attempted to call tool 'run_sql' which was not in request.tools.” The model needed another retrieval, but only `final_answer` was offered.
- **L6–L7 `fallback_answer` / `final`:** the fallback promoted `max_date: 2026-11-30.` to an `ok` answer. This confirms the false-success bug.

I then tried leaving both tools enabled after successful queries. That was also rejected: the next seven runs (`20261203-003353` through `20261203-003447`) ended `no_tool_call`; `20261203-003353-31103b` L5 shows Groq attempting the unsupported `'<|channel|>commentary'` tool. The current design restores the one-query contract: after successful SQL, offer only `final_answer`; keep `run_sql` available when SQL fails; and if finalization fails, preserve the query but report it as unverified. The relative-date feature below avoids the specific exploratory lookup that triggered the original bug.

**Alternatives rejected:** polishing the fallback would still assert the wrong metric; keeping both tools after every successful query reproduced invalid tool calls in seven runs; and retrying indefinitely would spend more tokens without making an incomplete query answer the question. The chosen behavior prefers an explicit unverified result over a confident but unsupported answer.

## Log-driven feature: relative-date context

The same run (`20261203-001057-9ed86b`, L2/L4) spent its first query on `MAX(order_date)` just to work out “last month.” `agent/schema_card.py` now derives the prior calendar month's inclusive range from the live maximum `orders.order_date` and includes it in the system prompt with an instruction to use it directly. For the logged data, the prompt gives `2026-11-30` as today and `2026-10-01` through `2026-10-31` as last month. A unit test derives the range from the live test database.

The local October revenue under the documented rule (delivered or shipped orders; line total is quantity × paid unit price; shipping excluded) is **₹830,135.50**. This is a database check, not a claim that a post-fix live model run has passed. No paired before/after eval result file was produced for this run, so the live model still needs a fresh trace/eval to verify the improvement.