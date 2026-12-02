"""All tunable settings in one place. Override via env vars or CLI flags."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    # Model. gpt-oss-120b is a production model on Groq with tool calling; the older
    # llama-3.3-70b-versatile was deprecated there in Aug 2026.
    model: str = os.environ.get("SHOP_AGENT_MODEL", "openai/gpt-oss-20b")
    reasoning_effort: str = os.environ.get(
        "SHOP_AGENT_REASONING", "medium"
    )  # gpt-oss only

    # Loop limits: every one of these stops a runaway run.
    max_steps: int = 8  # model calls per question
    max_nudges: int = 2  # times we remind the model to use a tool
    max_total_tokens: int = 60_000  # prompt + completion over the whole run

    # What the model is allowed to see from a query result.
    max_rows_to_model: int = 30
    max_result_chars: int = 6_000
    sql_timeout_s: float = 5.0

    # Model API calls.
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 5

    # Paths.
    raw_dir: Path = ROOT / "data" / "raw"
    db_path: Path = ROOT / "data" / "shop.db"
    log_dir: Path = ROOT / "logs"
