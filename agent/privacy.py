"""Privacy rules. Three layers, from strongest to weakest:

1. Data minimisation (primary): the database the agent can query is built from an
   ALLOW-LIST of columns. Names, emails, phones, street and pincode are never copied in,
   so the model cannot see them no matter what SQL it writes.
2. Query guard (second line): the SQLite authorizer in db.py refuses to read any column
   whose name is in PII_COLUMNS, even if a future schema change adds one by mistake.
3. Redaction (last line): anything that looks like an email or phone number is replaced
   before it reaches the model (user questions) or a log file (everything).
"""
import re

# Columns copied into the agent database. Anything not listed here is left behind.
AGENT_VISIBLE_COLUMNS = {
    "customers": ["customer_id", "city", "state", "signup_date", "tier", "acquisition_channel"],
    "products": ["product_id", "product_name", "category", "brand", "list_price", "cost_price", "is_active"],
    "orders": ["order_id", "customer_id", "order_date", "status", "payment_method", "shipping_fee"],
    "order_items": ["order_item_id", "order_id", "product_id", "quantity", "unit_price"],
}

# Column names the query guard refuses to read (layer 2).
PII_COLUMNS = frozenset({
    "name", "first_name", "last_name", "full_name", "email", "phone", "mobile",
    "address", "street", "pincode", "zip", "postal_code", "dob", "password",
})

# The invariant that makes layers 1 and 2 consistent.
assert not {c for cols in AGENT_VISIBLE_COLUMNS.values() for c in cols} & PII_COLUMNS

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<![\d.])(?:\+?91[\s-]?)?[6-9]\d{9}(?![\d.])")


def redact_text(text: str) -> str:
    """Best-effort regex redaction. It is a safety net, not the main control."""
    return _PHONE.sub("[PHONE]", _EMAIL.sub("[EMAIL]", text))


def count_redactions(text: str) -> int:
    return len(_EMAIL.findall(text)) + len(_PHONE.findall(text))


def redact_obj(obj):
    """Redact every string inside nested dicts/lists/tuples."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj
