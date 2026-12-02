"""Database layer: build the privacy-minimised database, and run guarded queries on it."""
import csv
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .privacy import AGENT_VISIBLE_COLUMNS, PII_COLUMNS

DDL = {
    "customers": """CREATE TABLE customers (
        customer_id INTEGER PRIMARY KEY, city TEXT, state TEXT, signup_date TEXT,
        tier TEXT, acquisition_channel TEXT)""",
    "products": """CREATE TABLE products (
        product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT, brand TEXT,
        list_price REAL, cost_price REAL, is_active INTEGER)""",
    "orders": """CREATE TABLE orders (
        order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(customer_id),
        order_date TEXT, status TEXT, payment_method TEXT, shipping_fee REAL)""",
    "order_items": """CREATE TABLE order_items (
        order_item_id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(order_id),
        product_id INTEGER REFERENCES products(product_id), quantity INTEGER, unit_price REAL)""",
}
INDEXES = [
    "CREATE INDEX idx_orders_customer ON orders(customer_id)",
    "CREATE INDEX idx_orders_date ON orders(order_date)",
    "CREATE INDEX idx_items_order ON order_items(order_id)",
    "CREATE INDEX idx_items_product ON order_items(product_id)",
]
_NUMERIC = {"INTEGER": int, "REAL": float}


def _convert(value: str, sql_type: str):
    """CSV gives strings; empty means NULL."""
    if value == "":
        return None
    return _NUMERIC.get(sql_type, str)(value)


def build_agent_db(raw_dir, db_path) -> dict:
    """Copy ONLY the allow-listed columns from the raw CSVs into a fresh SQLite file."""
    raw_dir, db_path = Path(raw_dir), Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    counts = {}
    try:
        for table, ddl in DDL.items():
            conn.execute(ddl)
            cols = AGENT_VISIBLE_COLUMNS[table]
            types = {r[1]: r[2] for r in conn.execute(f"PRAGMA table_info({table})")}
            with open(raw_dir / f"{table}.csv", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                missing = [c for c in cols if c not in (reader.fieldnames or [])]
                if missing:
                    raise ValueError(f"{table}.csv is missing columns {missing}")
                rows = [tuple(_convert(r[c], types[c]) for c in cols) for r in reader]
            marks = ",".join("?" * len(cols))
            conn.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({marks})", rows)
            counts[table] = len(rows)
        for stmt in INDEXES:
            conn.execute(stmt)
        conn.commit()
    finally:
        conn.close()
    return counts


# ---------------------------------------------------------------- guarded access

_BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit"}


def _authorizer(action, arg1, arg2, dbname, source):
    """SQLite calls this for every operation a statement wants to perform.
    Allow reading data; refuse everything else (writes, PRAGMA, ATTACH, DDL...)."""
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:  # arg1 = table, arg2 = column
        if (arg2 or "").lower() in PII_COLUMNS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:  # arg2 = function name
        return sqlite3.SQLITE_DENY if (arg2 or "").lower() in _BLOCKED_FUNCTIONS else sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def open_trusted(db_path) -> sqlite3.Connection:
    """Plain read-only connection for OUR code (schema card, eval scoring helpers).
    Never hand this to model-written SQL; that goes through GuardedConnection."""
    return sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)


class QueryError(Exception):
    """A query the agent wrote failed; the message is safe to show the model."""


@dataclass
class QueryResult:
    columns: list
    rows: list          # list of lists, at most max_rows
    truncated: bool     # True if the query had more rows than max_rows
    elapsed_ms: int


class GuardedConnection:
    """A read-only connection with the authorizer and a time limit attached."""

    def __init__(self, db_path, timeout_s: float = 5.0):
        # mode=ro: the OS-level file is opened read-only, so even a guard bug cannot write.
        self.conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.set_authorizer(_authorizer)
        self.timeout_s = timeout_s
        self._deadline = float("inf")
        # Called every 10k SQLite VM steps; returning non-zero aborts the query.
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > self._deadline else 0, 10_000)

    def close(self):
        self.conn.close()

    def query(self, sql: str, max_rows: int = 30) -> QueryResult:
        if not isinstance(sql, str) or not sql.strip():
            raise QueryError("The query is empty.")
        started = time.monotonic()
        self._deadline = started + self.timeout_s
        try:
            cur = self.conn.execute(sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            fetched = cur.fetchmany(max_rows + 1)
        except sqlite3.ProgrammingError as e:  # e.g. more than one statement
            raise QueryError(f"Only a single SELECT statement is allowed ({e}).") from None
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if "interrupted" in msg:
                raise QueryError(f"Query took longer than {self.timeout_s:.0f}s and was stopped. "
                                 "Make it cheaper (filter earlier, avoid cross joins).") from None
            if "not authorized" in msg or "prohibited" in msg:
                raise QueryError("Not allowed: only read-only SELECT queries on the columns listed "
                                 "in the schema are permitted (personal data columns do not exist here).") from None
            raise QueryError(msg) from None
        finally:
            self._deadline = float("inf")
        truncated = len(fetched) > max_rows
        rows = [[_clean(v) for v in r] for r in fetched[:max_rows]]
        return QueryResult(columns, rows, truncated, int((time.monotonic() - started) * 1000))


def _clean(v):
    """Make values small and JSON-friendly."""
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, bytes):
        return "<bytes>"
    if isinstance(v, str) and len(v) > 200:
        return v[:200] + "…"
    return v
