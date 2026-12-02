"""One JSONL file per run, one event per line. Every string is redacted before it is written."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .privacy import redact_obj


class RunLogger:
    def __init__(self, log_dir, run_id):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.path = Path(log_dir) / f"{run_id}.jsonl"
        self._t0 = time.monotonic()
        self._f = open(self.path, "a", encoding="utf-8", buffering=1)  # line-buffered: survives a crash

    def event(self, event, step=None, **fields):
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "t_ms": int((time.monotonic() - self._t0) * 1000),
                  "run_id": self.run_id, "step": step, "event": event, **fields}
        self._f.write(json.dumps(redact_obj(record), ensure_ascii=False, default=str) + "\n")

    def close(self):
        self._f.close()
