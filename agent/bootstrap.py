"""Make sure the local database exists. First run builds it (about a second)."""
from data.generate import generate
from .config import Config
from .db import build_agent_db


def ensure_data(cfg: Config, rebuild: bool = False):
    if cfg.db_path.exists() and not rebuild:
        return False
    if rebuild or not (cfg.raw_dir / "customers.csv").exists():
        generate(cfg.raw_dir)
    build_agent_db(cfg.raw_dir, cfg.db_path)
    return True
