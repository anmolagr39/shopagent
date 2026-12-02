"""Tests the eval pipeline itself: the ground truth is valid, the scorer passes correct work and
catches wrong work, and the parallel runner keeps runs apart. No real model is involved."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor

from evals.run_evals import load_questions, run_one, summarize, validate_ground_truth
from evals.scoring import results_match, scalar_in_answer
from tests.helpers import turn, call
from tests.support import test_config


class OracleLLM:
    """A 'perfect model' for tests: runs the ground-truth SQL, then states the first value."""

    def __init__(self, questions, override=None):
        self.by_text = {q["question"]: q for q in questions}
        self.override = override or {}

    def chat(self, messages, tools=None):
        q = self.by_text[messages[1]["content"]]
        if messages[-1]["role"] == "tool":
            data = json.loads(messages[-1]["content"])
            first = data["rows"][0][-1] if data.get("rows") else "no rows"
            return turn(call("final_answer", answerable=True, answer=f"The answer is {first}.", query_id=data["query_id"]))
        if q["expect"] == "decline":
            return turn(call("final_answer", answerable=False, answer="This database cannot answer that."))
        sql = self.override.get(q["id"], q["gt_sql"]) or "SELECT COUNT(*) FROM customers"
        return turn(call("run_sql", purpose="oracle", query=sql))


class EvalPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = test_config()
        cls.questions = load_questions()

    def test_there_are_enough_varied_questions(self):
        self.assertGreaterEqual(len(self.questions), 20)
        self.assertGreaterEqual(len({q["category"] for q in self.questions}), 8)
        self.assertEqual(len({q["id"] for q in self.questions}), len(self.questions))

    def test_every_ground_truth_query_runs(self):
        validate_ground_truth(self.cfg, self.questions)

    def test_perfect_model_passes_everything(self):
        llm = OracleLLM(self.questions)
        rows = [run_one(q, llm, self.cfg) for q in self.questions]
        failed = [(r["id"], r["reasons"]) for r in rows if r["passed"] is False]
        self.assertEqual(failed, [])
        self.assertEqual({r["id"] for r in rows if r["passed"] is None}, {"q24", "q25"})  # no ground truth: manual review
        self.assertIn("passed", summarize(rows))

    def test_scorer_catches_a_wrong_answer(self):
        # q03 without the status filter counts cancelled/returned/pending orders as revenue
        wrong = ("SELECT ROUND(SUM(oi.quantity*oi.unit_price),2) FROM order_items oi JOIN orders o ON o.order_id=oi.order_id "
                 "WHERE o.order_date BETWEEN '2025-01-01' AND '2025-12-31'")
        q = [q for q in self.questions if q["id"] == "q03"]
        row = run_one(q[0], OracleLLM(q, override={"q03": wrong}), self.cfg)
        self.assertFalse(row["passed"])
        self.assertFalse(row["sql_match"])

    def test_scorer_catches_prose_that_disagrees_with_the_sql(self):
        q = [q for q in self.questions if q["id"] == "q01"][0]

        class Liar(OracleLLM):
            def chat(self, messages, tools=None):
                if messages[-1]["role"] == "tool":
                    return turn(call("final_answer", answerable=True, answer="We have 700 customers.", query_id="q1"))
                return super().chat(messages, tools)
        row = run_one(q, Liar([q]), self.cfg)
        self.assertTrue(row["sql_match"])
        self.assertFalse(row["answer_ok"])
        self.assertFalse(row["passed"])

    def test_a_decline_is_required_for_unanswerable_questions(self):
        q = [q for q in self.questions if q["id"] == "q26"][0]
        row = run_one(q, OracleLLM([dict(q, expect="answer", gt_sql="SELECT COUNT(*) FROM customers")]), self.cfg)
        self.assertFalse(row["passed"])

    def test_parallel_runs_do_not_mix_logs_or_results(self):
        qs = [q for q in self.questions if q["gt_sql"]][:12]
        llm = OracleLLM(qs)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda q: run_one(q, llm, self.cfg), qs))
        self.assertTrue(all(r["passed"] for r in rows))
        self.assertEqual(len({r["log"] for r in rows}), len(qs))          # one log file per run
        for q, r in zip(qs, rows):                                       # each log belongs to its own question
            with open(r["log"], encoding="utf-8") as f:
                self.assertEqual(json.loads(f.readline())["question"], q["question"])


class ScorerUnits(unittest.TestCase):
    def test_result_matching_rules(self):
        self.assertTrue(results_match([[5]], [[5.0]]))
        self.assertTrue(results_match([["a", 1], ["b", 2]], [["b", 2], ["a", 1]]))
        self.assertFalse(results_match([["a", 1], ["b", 2]], [["a", 2], ["b", 1]]))      # rows must stay aligned
        self.assertFalse(results_match([["a", 1], ["b", 2]], [["b", 2], ["a", 1]], ordered=True))
        self.assertTrue(results_match([[7]], [["Mumbai", 7]]))                           # extra columns are fine
        self.assertFalse(results_match([[7.1]], [[7.5]]))
        self.assertFalse(results_match([[1]], []))

    def test_number_in_prose(self):
        self.assertTrue(scalar_in_answer("Revenue was INR 1,574,472.00.", 1574472.0))
        self.assertFalse(scalar_in_answer("About INR 1.5 million.", 1574472.0))


if __name__ == "__main__":
    unittest.main()
