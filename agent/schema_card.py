"""Builds the schema text shown to the model from the LIVE database plus dictionary.py."""

from datetime import date, timedelta

from .dictionary import BUSINESS_RULES, ENUM_COLUMNS, TABLES


def table_columns(conn, table: str):
    """[(name, type)] read from the database itself."""
    return [(r[1], r[2]) for r in conn.execute(f"PRAGMA table_info({table})")]


def build_schema_card(conn) -> str:
    """`conn` is a trusted read-only connection (db.open_trusted), not the guarded one."""
    lines = ["DATABASE SCHEMA (SQLite)"]
    for table, meta in TABLES.items():
        n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        lines.append(f"\nTable {table} ({n} rows) - {meta['description']}")
        for col, typ in table_columns(conn, table):
            lines.append(f"  - {col} {typ}: {meta['columns'].get(col, '')}")
    lines.append("\nALLOWED VALUES (use these exact spellings)")
    for table, col in ENUM_COLUMNS:
        vals = [
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL ORDER BY {col}"
            )
        ]
        lines.append(f"  - {table}.{col}: {', '.join(repr(v) for v in vals)}")
    first, last = conn.execute(
        "SELECT MIN(order_date), MAX(order_date) FROM orders"
    ).fetchone()
    lines.append(f"\nDATA COVERS orders from {first} to {last}.")
    if last:
        latest = date.fromisoformat(last)
        previous_month_end = latest.replace(day=1) - timedelta(days=1)
        previous_month_start = previous_month_end.replace(day=1)
        lines.append(
            f"RELATIVE DATE ANCHOR: Treat {last} as today. 'Last month' means "
            f"{previous_month_start.isoformat()} through {previous_month_end.isoformat()}. "
            "Use this range in the requested query; do not query for the anchor separately."
        )
    lines.append("\nBUSINESS RULES")
    lines.extend(f"  - {r}" for r in BUSINESS_RULES)
    return "\n".join(lines)
