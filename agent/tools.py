"""The two tools the model can call, and the code that runs them."""

import json
from dataclasses import dataclass, field

from .db import GuardedConnection, QueryError

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run ONE read-only SQLite SELECT query and get back its rows (max 30). "
            "The result includes a query_id you can cite in final_answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "purpose": {
                        "type": "string",
                        "description": "One short sentence: what this query will tell you.",
                    },
                    "query": {
                        "type": "string",
                        "description": "A single SQLite SELECT statement.",
                    },
                },
                "required": ["purpose", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "final_answer",
            "description": "Finish the run. Call exactly once, when you are done.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answerable": {
                        "type": "boolean",
                        "description": "False if the database cannot answer the question.",
                    },
                    "answer": {
                        "type": "string",
                        "description": "The answer for the user, 1-3 sentences.",
                    },
                    "query_id": {
                        "type": "string",
                        "description": "query_id of the run_sql call the answer is based on. "
                        "Required when answerable is true.",
                    },
                },
                "required": ["answerable", "answer"],
            },
        },
    },
]


@dataclass
class ToolOutcome:
    content: str  # exactly what the model sees
    ok: bool
    summary: str  # one line for the log
    final: dict | None = None  # set when final_answer was accepted
    meta: dict = field(default_factory=dict)


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _error(msg, summary=None) -> ToolOutcome:
    return ToolOutcome(_json({"error": msg}), False, summary or msg[:120])


class ToolBox:
    """One per run. Holds the run's connection and every query it has executed."""

    def __init__(self, gc: GuardedConnection, max_rows: int, max_chars: int):
        self.gc, self.max_rows, self.max_chars = gc, max_rows, max_chars
        self.queries = {}  # query_id -> (sql, QueryResult)
        self._query_cache = {}  # normalized SQL -> (query_id, ToolOutcome)

    def execute(self, name, args) -> ToolOutcome:
        if name == "run_sql":
            return self._run_sql(args)
        if name == "final_answer":
            return self._final_answer(args)
        return _error(f"Unknown tool '{name}'. Available tools: run_sql, final_answer.")

    def _run_sql(self, args) -> ToolOutcome:
        sql = args.get("query")
        if not isinstance(sql, str) or not sql.strip():
            return _error("run_sql needs a 'query' string.")
        cache_key = sql.strip().removesuffix(";").strip()
        if cache_key in self._query_cache:
            qid, previous = self._query_cache[cache_key]
            payload = json.loads(previous.content)
            payload["note"] = (
                f"Already ran as {qid}; reuse this result instead of repeating the query."
            )
            text = _json(payload)
            while len(text) > self.max_chars and payload.get("rows"):
                payload["rows"] = payload["rows"][: len(payload["rows"]) // 2]
                payload["row_count"] = len(payload["rows"])
                payload["truncated"] = True
                text = _json(payload)
            return ToolOutcome(
                text,
                True,
                f"{qid}: duplicate query reused",
                meta={**previous.meta, "duplicate": True},
            )
        try:
            res = self.gc.query(sql, self.max_rows)
        except QueryError as e:
            return _error(str(e), f"SQL error: {str(e)[:100]}")
        qid = f"q{len(self.queries) + 1}"
        self.queries[qid] = (sql, res)
        rows, truncated = res.rows, res.truncated

        def render():
            payload = {
                "query_id": qid,
                "columns": res.columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
            }
            if truncated:
                payload["note"] = (
                    "Result was cut short. Aggregate or filter in SQL instead of reading raw rows."
                )
            return _json(payload)

        text = render()
        while (
            len(text) > self.max_chars and rows
        ):  # protect the token budget: halve until it fits
            rows, truncated = rows[: len(rows) // 2], True
            text = render()
        outcome = ToolOutcome(
            text,
            True,
            f"{qid}: {len(rows)} rows" + (" (truncated)" if truncated else ""),
            meta={
                "query_id": qid,
                "elapsed_ms": res.elapsed_ms,
                "row_count": len(rows),
                "truncated": truncated,
            },
        )
        self._query_cache[cache_key] = (qid, outcome)
        return outcome

    def _final_answer(self, args) -> ToolOutcome:
        answer, answerable = args.get("answer"), args.get("answerable")
        if not isinstance(answer, str) or not answer.strip():
            return _error("final_answer needs a non-empty 'answer'.")
        if not isinstance(answerable, bool):
            return _error("final_answer needs 'answerable' as true or false.")
        if not answerable:
            return ToolOutcome(
                _json({"status": "accepted"}),
                True,
                "declined",
                final={
                    "answerable": False,
                    "answer": answer.strip(),
                    "query_id": None,
                    "sql": None,
                    "columns": [],
                    "rows": [],
                },
            )
        qid = args.get("query_id")
        if qid not in self.queries:
            have = ", ".join(self.queries) or "none yet"
            return _error(
                f"query_id {qid!r} does not match a query you ran (available: {have}). "
                "Run the query first, then cite its query_id."
            )
        sql, res = self.queries[qid]
        return ToolOutcome(
            _json({"status": "accepted"}),
            True,
            f"answer based on {qid}",
            final={
                "answerable": True,
                "answer": answer.strip(),
                "query_id": qid,
                "sql": sql,
                "columns": res.columns,
                "rows": res.rows[:20],
            },
        )
