import csv
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from agent.db import GuardedConnection, QueryError, open_trusted
from agent.dictionary import TABLES
from agent.privacy import (
    AGENT_VISIBLE_COLUMNS,
    PII_COLUMNS,
    count_redactions,
    redact_obj,
    redact_text,
)
from agent.schema_card import build_schema_card
from data.generate import generate

from tests.support import fetch, test_config


class AgentDatabaseHasNoPII(unittest.TestCase):
    def test_pii_columns_do_not_exist_in_agent_db(self):
        for table in AGENT_VISIBLE_COLUMNS:
            cols = {r[1] for r in fetch(f"PRAGMA table_info({table})")}
            self.assertFalse(
                cols & PII_COLUMNS, f"{table} exposes {cols & PII_COLUMNS}"
            )

    def test_raw_personal_values_are_not_in_the_database_file(self):
        cfg = test_config()
        with open(cfg.raw_dir / "customers.csv", newline="", encoding="utf-8") as f:
            sample = list(csv.DictReader(f))[:25]
        conn = open_trusted(cfg.db_path)
        dump = "\n".join(conn.iterdump())
        conn.close()
        for row in sample:
            for field in ("name", "email", "phone", "street", "pincode"):
                self.assertNotIn(row[field], dump)

    def test_dictionary_matches_database_columns(self):
        for table, meta in TABLES.items():
            db_cols = {r[1] for r in fetch(f"PRAGMA table_info({table})")}
            self.assertEqual(db_cols, set(meta["columns"]), table)
            self.assertEqual(db_cols, set(AGENT_VISIBLE_COLUMNS[table]), table)

    def test_generator_is_deterministic(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            generate(a)
            generate(b)
            for name in ("customers", "products", "orders", "order_items"):
                self.assertEqual(
                    (Path(a) / f"{name}.csv").read_bytes(),
                    (Path(b) / f"{name}.csv").read_bytes(),
                )


class Redaction(unittest.TestCase):
    def test_email_and_phone_are_redacted(self):
        text = "mail priya.sharma12@gmail.com or call 9876543210 / +91 98765 43210 / +91-9876543210"
        out = redact_text(text)
        self.assertNotIn("@gmail", out)
        self.assertNotIn("9876543210", out)
        self.assertIn("[EMAIL]", out)
        self.assertGreaterEqual(count_redactions(text), 3)

    def test_ordinary_numbers_survive(self):
        text = "Revenue 1574472.0 across 2198 orders; order 17; 2025-11-30"
        self.assertEqual(redact_text(text), text)

    def test_redacts_inside_nested_structures(self):
        out = redact_obj({"a": ["x@y.io", {"b": "call 9123456789"}], "n": 5})
        self.assertEqual(out, {"a": ["[EMAIL]", {"b": "call [PHONE]"}], "n": 5})


class SchemaCardDates(unittest.TestCase):
    def test_relative_last_month_range_comes_from_live_data(self):
        conn = open_trusted(test_config().db_path)
        self.addCleanup(conn.close)
        latest_raw = conn.execute("SELECT MAX(order_date) FROM orders").fetchone()[0]
        latest = date.fromisoformat(latest_raw)
        end = latest.replace(day=1) - timedelta(days=1)
        start = end.replace(day=1)
        card = build_schema_card(conn)
        self.assertIn(f"Treat {latest_raw} as today", card)
        self.assertIn(
            f"'Last month' means {start.isoformat()} through {end.isoformat()}", card
        )
        self.assertIn("do not query for the anchor separately", card)


class QueryGuard(unittest.TestCase):
    def setUp(self):
        self.gc = GuardedConnection(test_config().db_path, timeout_s=0.5)
        self.addCleanup(self.gc.close)

    def count(self, table):
        return fetch(f"SELECT COUNT(*) FROM {table}")[0][0]

    def test_select_works(self):
        r = self.gc.query("SELECT COUNT(*) FROM customers")
        self.assertEqual(r.rows, [[600]])

    def test_writes_and_admin_statements_are_refused(self):
        before = self.count("orders")
        for sql in [
            "DELETE FROM orders",
            "DROP TABLE orders",
            "UPDATE orders SET status='x'",
            "INSERT INTO customers (customer_id) VALUES (999999)",
            "PRAGMA table_info(orders)",
            "ATTACH DATABASE ':memory:' AS x",
            "CREATE TABLE t (a)",
            "SELECT load_extension('x')",
        ]:
            with self.assertRaises(QueryError, msg=sql):
                self.gc.query(sql)
        self.assertEqual(self.count("orders"), before)

    def test_multiple_statements_refused(self):
        with self.assertRaises(QueryError):
            self.gc.query("SELECT 1; DROP TABLE orders")

    def test_sql_errors_become_readable_messages(self):
        with self.assertRaises(QueryError) as cm:
            self.gc.query("SELECT revenue FROM orders")
        self.assertIn("no such column", str(cm.exception))

    def test_pii_column_names_are_blocked_even_if_a_table_has_them(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.db"
            c = sqlite3.connect(path)
            c.execute("CREATE TABLE people (id INTEGER, email TEXT)")
            c.execute("INSERT INTO people VALUES (1, 'a@b.co')")
            c.commit()
            c.close()
            gc = GuardedConnection(path)
            self.assertEqual(gc.query("SELECT id FROM people").rows, [[1]])
            for sql in [
                "SELECT email FROM people",
                "SELECT * FROM people",
                "SELECT UPPER(email) FROM people",
            ]:
                with self.assertRaises(QueryError, msg=sql):
                    gc.query(sql)
            gc.close()

    def test_runaway_query_is_stopped(self):
        with self.assertRaises(QueryError) as cm:
            self.gc.query(
                "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT COUNT(*) FROM r"
            )
        self.assertIn("longer than", str(cm.exception))
        self.assertEqual(
            self.gc.query("SELECT 1").rows, [[1]]
        )  # connection still usable afterwards

    def test_row_cap_and_truncation_flag(self):
        r = self.gc.query("SELECT * FROM order_items", max_rows=30)
        self.assertEqual(len(r.rows), 30)
        self.assertTrue(r.truncated)
        self.assertFalse(
            self.gc.query(
                "SELECT * FROM products WHERE product_id <= 3", max_rows=30
            ).truncated
        )

    def test_empty_query(self):
        with self.assertRaises(QueryError):
            self.gc.query("   ")


if __name__ == "__main__":
    unittest.main()
