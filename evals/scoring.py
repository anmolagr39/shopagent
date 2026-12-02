"""Scoring: does the agent's final SQL return what the ground-truth SQL returns?

This is "execution accuracy": we compare RESULTS, not SQL text, because many different
queries are correct. We run the agent's SQL ourselves; we do not trust the model's prose.
"""
import itertools
import math
import re

from agent.db import GuardedConnection

BIG = 100_000  # compare full results, not the 30-row preview the model saw


def _norm(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return v.strip() if isinstance(v, str) else v


def _eq(a, b):
    a, b = _norm(a), _norm(b)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-3, abs_tol=0.051)  # tolerates 1-decimal rounding
    return a == b


def _row_eq(r1, r2):
    return len(r1) == len(r2) and all(_eq(x, y) for x, y in zip(r1, r2))


def _rows_match(gt, got, ordered):
    if len(gt) != len(got):
        return False
    if ordered:
        return all(_row_eq(a, b) for a, b in zip(gt, got))
    remaining = list(got)
    for g in gt:  # multiset match, tolerant of float noise
        for i, r in enumerate(remaining):
            if _row_eq(g, r):
                del remaining[i]
                break
        else:
            return False
    return True


def results_match(gt_rows, got_rows, ordered=False) -> bool:
    """Every ground-truth column must appear in the agent's result (it may add extra columns,
    e.g. a name next to a count), and the rows must line up."""
    if not gt_rows and not got_rows:
        return True
    if not gt_rows or not got_rows:
        return False
    k, n = len(gt_rows[0]), len(got_rows[0])
    if n < k:
        return False
    for cols in itertools.permutations(range(n), k):
        if _rows_match(gt_rows, [[r[c] for c in cols] for r in got_rows], ordered):
            return True
    return False


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def scalar_in_answer(answer: str, value) -> bool:
    """For single-number ground truths: does the prose actually state that number?"""
    nums = []
    for m in _NUM.findall(answer or ""):
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return any(math.isclose(n, float(value), rel_tol=1e-3, abs_tol=0.051) for n in nums)


def score(question: dict, result, db_path) -> dict:
    """Returns {'passed': True/False/None, 'reasons': [...]}. None = needs a human (no ground truth)."""
    reasons = []
    if question["expect"] == "decline":
        ok = result.status == "declined"
        return {"passed": ok, "reasons": [] if ok else [f"expected a decline, got status={result.status}"]}
    if result.status != "ok":
        return {"passed": False, "reasons": [f"no answer (status={result.status})"]}
    if question["gt_sql"] is None:
        return {"passed": None, "reasons": ["no ground truth: review the log by hand"]}
    gc = GuardedConnection(db_path, timeout_s=10)
    try:
        gt = gc.query(question["gt_sql"], BIG).rows
        try:
            got = gc.query(result.sql, BIG).rows
        except Exception as e:  # the SQL ran during the agent's run, so this should not happen
            return {"passed": False, "reasons": [f"final SQL failed on re-run: {e}"]}
    finally:
        gc.close()
    sql_match = results_match(gt, got, question.get("ordered", False))
    if not sql_match:
        reasons.append(f"result mismatch: expected {gt[:3]}{'...' if len(gt) > 3 else ''}, agent SQL returned {got[:3]}{'...' if len(got) > 3 else ''}")
    answer_ok = None  # only checkable when the truth is one number
    if len(gt) == 1 and len(gt[0]) == 1 and isinstance(gt[0][0], (int, float)):
        answer_ok = scalar_in_answer(result.answer, gt[0][0])
        if not answer_ok:
            reasons.append(f"answer text does not state the number {gt[0][0]}")
    return {"passed": not reasons, "reasons": reasons, "sql_match": sql_match, "answer_ok": answer_ok}
