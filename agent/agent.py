"""The agent loop: question in -> (plan, tool calls, tool results)* -> answer + SQL out.

One run is strictly sequential: each model call needs the previous tool result, so there is
nothing safe to parallelise inside a run. Parallelism happens ACROSS runs (see evals/run_evals.py).
"""

import json
import time
import traceback
import uuid
from dataclasses import dataclass, field

from .config import Config
from .db import GuardedConnection, open_trusted
from .llm import LLMError, ToolUseFailed
from .logger import RunLogger
from .privacy import count_redactions, redact_text
from .prompts import SYSTEM_PROMPT
from .schema_card import build_schema_card
from .tools import TOOL_SPECS, ToolBox, ToolOutcome, _error


@dataclass
class RunResult:
    run_id: str
    question: str  # as sent to the model (after redaction)
    status: str  # ok | declined | max_steps | token_budget | no_tool_call | llm_error | crash
    answer: str | None
    sql: str | None
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    steps: int = 0
    tokens: dict = field(
        default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0}
    )
    duration_s: float = 0.0
    log_path: str = ""
    error: str | None = None


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _parse_args(raw: str):
    """Returns (dict, None) or (None, error message)."""
    try:
        args = json.loads(raw) if raw.strip() else {}
    except ValueError as e:
        return None, f"Tool arguments were not valid JSON ({e}). Send a JSON object."
    if not isinstance(args, dict):
        return None, "Tool arguments must be a JSON object."
    return args, None


def _mark_query_unanswered(
    res: RunResult, toolbox: ToolBox, logger, step: int, reason: str
):
    """Keep successful retrieval for inspection without presenting it as an answer."""
    qid, (sql, result) = next(reversed(toolbox.queries.items()))
    res.status = "no_tool_call"
    res.answer = (
        "I couldn't verify a final answer from the query results. Please retry."
    )
    res.sql, res.columns, res.rows = sql, result.columns, result.rows[:20]
    logger.event("query_unanswered", step, query_id=qid, reason=reason)


def run_agent(question: str, llm, cfg: Config, run_id: str | None = None) -> RunResult:
    run_id = run_id or new_run_id()
    t0 = time.monotonic()
    logger = RunLogger(cfg.log_dir, run_id)
    clean_q = redact_text(
        question
    )  # personal data typed into the question never reaches the model
    res = RunResult(run_id, clean_q, "crash", None, None, log_path=str(logger.path))
    gc = None
    try:
        trusted = open_trusted(cfg.db_path)
        system_prompt = SYSTEM_PROMPT.replace("{schema}", build_schema_card(trusted))
        trusted.close()
        gc = GuardedConnection(cfg.db_path, cfg.sql_timeout_s)
        toolbox = ToolBox(gc, cfg.max_rows_to_model, cfg.max_result_chars)
        logger.event(
            "run_start",
            question=clean_q,
            redactions=count_redactions(question),
            model=cfg.model,
            config={
                "max_steps": cfg.max_steps,
                "max_total_tokens": cfg.max_total_tokens,
                "max_rows_to_model": cfg.max_rows_to_model,
                "sql_timeout_s": cfg.sql_timeout_s,
                "reasoning_effort": cfg.reasoning_effort,
            },
            tools=[t["function"]["name"] for t in TOOL_SPECS],
            system_prompt=system_prompt,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": clean_q},
        ]
        final, nudges, plan_logged = None, 0, False

        while final is None:
            if res.steps >= cfg.max_steps:
                res.status = "max_steps"
                break
            if res.tokens["total"] >= cfg.max_total_tokens:
                res.status = "token_budget"
                break
            res.steps += 1
            step = res.steps

            # ---- model call
            active_tools = TOOL_SPECS
            if toolbox.queries:
                active_tools = [
                    t for t in TOOL_SPECS if t["function"]["name"] == "final_answer"
                ]
            try:
                resp = llm.chat(messages, active_tools)
            except ToolUseFailed as e:
                logger.event(
                    "llm_error",
                    step,
                    kind=e.kind,
                    message=e.message,
                    retries=e.attempts,
                    failed_generation=(e.failed_generation or "")[:1000],
                    recoverable=not bool(toolbox.queries),
                )
                if toolbox.queries:
                    _mark_query_unanswered(
                        res,
                        toolbox,
                        logger,
                        step,
                        "model produced an invalid tool call",
                    )
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": "Your last tool call was malformed and was rejected. "
                        "Call the tool again with valid JSON arguments.",
                    }
                )
                continue
            except LLMError as e:
                logger.event(
                    "llm_error",
                    step,
                    kind=e.kind,
                    message=e.message,
                    retries=e.attempts,
                    recoverable=False,
                )
                res.status, res.error = "llm_error", str(e)
                break
            for k, v in (
                ("prompt", "prompt_tokens"),
                ("completion", "completion_tokens"),
                ("total", "total_tokens"),
            ):
                res.tokens[k] += resp.usage.get(v, 0)
            logger.event(
                "llm_call",
                step,
                model=resp.model,
                latency_ms=resp.latency_ms,
                usage=resp.usage,
                finish_reason=resp.finish_reason,
                content=resp.content,
                reasoning=resp.reasoning,
                tool_calls=[{"id": c.id, "name": c.name} for c in resp.tool_calls],
                retries=resp.attempts,
            )

            assistant = {"role": "assistant", "content": resp.content or None}
            if resp.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in resp.tool_calls
                ]

            # ---- the plan: the model's own words if it wrote any, else the purpose of its first query
            parsed = [_parse_args(c.arguments) for c in resp.tool_calls]
            if not plan_logged:
                if resp.content and resp.content.strip():
                    logger.event(
                        "plan", step, source="assistant_text", text=resp.content.strip()
                    )
                    plan_logged = True
                elif parsed and parsed[0][0] and parsed[0][0].get("purpose"):
                    logger.event(
                        "plan",
                        step,
                        source="first_tool_purpose",
                        text=parsed[0][0]["purpose"],
                    )
                    plan_logged = True

            # ---- no tool call: remind the model how to proceed, a limited number of times
            if not resp.tool_calls and toolbox.queries:
                _mark_query_unanswered(
                    res,
                    toolbox,
                    logger,
                    step,
                    "model returned no tool call after a successful query",
                )
                break
            if not resp.tool_calls:
                nudges += 1
                logger.event(
                    "nudge", step, count=nudges, finish_reason=resp.finish_reason
                )
                if nudges > cfg.max_nudges:
                    res.status, res.answer = "no_tool_call", resp.content
                    break
                messages += [
                    assistant,
                    {
                        "role": "user",
                        "content": "Continue by calling a tool: run_sql to query "
                        "the database, or final_answer to finish.",
                    },
                ]
                continue

            # ---- run tool calls in order (sequential and deterministic)
            messages.append(assistant)
            for call, (args, err) in zip(resp.tool_calls, parsed):
                t_tool = time.monotonic()
                outcome: ToolOutcome = (
                    _error(err) if err else toolbox.execute(call.name, args)
                )
                logger.event(
                    "tool_call",
                    step,
                    call_id=call.id,
                    tool=call.name,
                    args=args if args is not None else call.arguments,
                    ok=outcome.ok,
                    summary=outcome.summary,
                    result=outcome.content,
                    duration_ms=int((time.monotonic() - t_tool) * 1000),
                    **outcome.meta,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": outcome.content,
                    }
                )
                if outcome.final:
                    final = outcome.final
                    break

        if final:
            res.status = "ok" if final["answerable"] else "declined"
            res.answer, res.sql, res.columns, res.rows = (
                final["answer"],
                final["sql"],
                final["columns"],
                final["rows"],
            )
            logger.event(
                "final",
                res.steps,
                status=res.status,
                answer=res.answer,
                query_id=final["query_id"],
                sql=res.sql,
                columns=res.columns,
                rows=res.rows,
            )
    except Exception as e:  # a bug in OUR code: record it, never lose the log
        res.status, res.error = "crash", f"{type(e).__name__}: {e}"
        logger.event(
            "crash", res.steps, error=res.error, traceback=traceback.format_exc()
        )
    finally:
        res.duration_s = round(time.monotonic() - t0, 2)
        logger.event(
            "run_end",
            res.steps,
            status=res.status,
            steps=res.steps,
            tokens=res.tokens,
            duration_s=res.duration_s,
            error=res.error,
        )
        logger.close()
        if gc:
            gc.close()
    return res
