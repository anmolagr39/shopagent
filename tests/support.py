"""Shared test fixture: a small database built once per test process."""
import dataclasses
import tempfile
from pathlib import Path

from agent.bootstrap import ensure_data
from agent.config import Config

_cfg = None


def test_config() -> Config:
    """Config pointing at a temp database + temp log dir (built once, ~1s)."""
    global _cfg
    if _cfg is None:
        tmp = Path(tempfile.mkdtemp(prefix="shop-agent-test-"))
        _cfg = dataclasses.replace(Config(), raw_dir=tmp / "raw", db_path=tmp / "shop.db", log_dir=tmp / "logs")
        ensure_data(_cfg)
    return _cfg


def fetch(sql, *params):
    """Run a query on the test database with a trusted connection and close it again."""
    from agent.db import open_trusted
    conn = open_trusted(test_config().db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()
