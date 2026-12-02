import json
import unittest

from agent.llm import GroqLLM, LLMError, ToolUseFailed

OK_BODY = json.dumps(
    {
        "model": "m",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "reasoning": "thinking",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "run_sql",
                                "arguments": '{"query":"SELECT 1"}',
                            },
                        }
                    ],
                },
            }
        ],
    }
)


def err(message, code=None, failed=None):
    return json.dumps(
        {"error": {"message": message, "code": code, "failed_generation": failed}}
    )


class FakeHTTP:
    """Replays (status, headers, body) tuples or raises exceptions."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), 0

    def __call__(self, url, headers, payload, timeout):
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.now, self.slept = 1000.0, []

    def time(self):
        return self.now

    def sleep(self, s):
        self.slept.append(round(s, 2))
        self.now += s


def client(*responses, retries=5):
    clk, http = Clock(), FakeHTTP(*responses)
    return (
        GroqLLM(
            "key",
            "openai/gpt-oss-120b",
            "medium",
            max_retries=retries,
            post=http,
            sleep=clk.sleep,
            clock=clk.time,
        ),
        clk,
        http,
    )


class GroqClient(unittest.TestCase):
    def test_parses_a_normal_response(self):
        llm, _, _ = client((200, {}, OK_BODY))
        r = llm.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
        self.assertEqual(r.tool_calls[0].name, "run_sql")
        self.assertEqual(r.usage["total_tokens"], 15)
        self.assertEqual(r.reasoning, "thinking")

    def test_request_shape(self):
        sent = {}

        def post(url, headers, payload, timeout):
            sent.update(payload=payload, headers=headers)
            return 200, {}, OK_BODY

        GroqLLM("k", "openai/gpt-oss-120b", "medium", post=post).chat(
            [{"role": "user", "content": "x"}], tools=[{"a": 1}]
        )
        self.assertEqual(sent["payload"]["tool_choice"], "required")
        self.assertEqual(sent["payload"]["reasoning_effort"], "medium")
        self.assertEqual(sent["headers"]["Authorization"], "Bearer k")
        sent.clear()
        GroqLLM("k", "llama-3.1-8b-instant", "medium", post=post).chat(
            [{"role": "user", "content": "x"}]
        )
        self.assertNotIn(
            "reasoning_effort", sent["payload"]
        )  # only sent to models that accept it
        self.assertNotIn("tools", sent["payload"])

    def test_single_tool_is_forced_by_name(self):
        sent = {}

        def post(url, headers, payload, timeout):
            sent.update(payload=payload)
            return 200, {}, OK_BODY

        tool = {"type": "function", "function": {"name": "final_answer"}}
        GroqLLM("k", "openai/gpt-oss-120b", post=post).chat([], tools=[tool])
        self.assertEqual(
            sent["payload"]["tool_choice"],
            {"type": "function", "function": {"name": "final_answer"}},
        )

    def test_rate_limit_waits_for_retry_after_then_succeeds(self):
        llm, clk, http = client(
            (
                429,
                {"retry-after": "7"},
                err("Rate limit reached for tokens per minute"),
            ),
            (200, {}, OK_BODY),
        )
        r = llm.chat([])
        self.assertEqual(http.calls, 2)
        self.assertEqual(clk.slept, [7.0])
        self.assertEqual(
            r.attempts[0]["status"], 429
        )  # the retry is visible in the log
        self.assertEqual(r.attempts[0]["wait_s"], 7.0)

    def test_cooldown_is_shared_so_other_workers_also_wait(self):
        llm, clk, _ = client(
            (429, {"retry-after": "5"}, err("slow down")),
            (200, {}, OK_BODY),
            (200, {}, OK_BODY),
        )
        llm.chat([])  # worker A hits the limit and waits 5s
        clk.now -= 3  # worker B arrives while the cooldown still has 3s left
        clk.slept.clear()
        llm.chat([])
        self.assertEqual(clk.slept, [3.0])

    def test_daily_quota_fails_immediately(self):
        llm, clk, http = client(
            (
                429,
                {"retry-after": "60"},
                err(
                    "Rate limit reached for model in organization on tokens per day (TPD)"
                ),
            )
        )
        with self.assertRaises(LLMError) as cm:
            llm.chat([])
        self.assertEqual(
            (cm.exception.kind, http.calls, clk.slept), ("daily_quota", 1, [])
        )

    def test_huge_retry_after_is_not_waited_out(self):
        llm, _, http = client((429, {"retry-after": "3600"}, err("limit")))
        with self.assertRaises(LLMError) as cm:
            llm.chat([])
        self.assertEqual((cm.exception.kind, http.calls), ("rate_limited", 1))

    def test_bad_key_fails_fast_with_a_clear_message(self):
        llm, _, http = client((401, {}, err("Invalid API Key")))
        with self.assertRaises(LLMError) as cm:
            llm.chat([])
        self.assertEqual((cm.exception.kind, http.calls), ("auth", 1))
        self.assertIn("GROQ_API_KEY", str(cm.exception))

    def test_server_errors_and_network_errors_are_retried(self):
        llm, clk, http = client(
            (503, {}, err("overloaded")), TimeoutError("timed out"), (200, {}, OK_BODY)
        )
        r = llm.chat([])
        self.assertEqual((http.calls, len(clk.slept), len(r.attempts)), (3, 2, 2))

    def test_gives_up_after_max_retries(self):
        llm, _, http = client(
            (500, {}, err("x")), (500, {}, err("x")), (500, {}, err("x")), retries=3
        )
        with self.assertRaises(LLMError) as cm:
            llm.chat([])
        self.assertEqual(
            (cm.exception.kind, http.calls, len(cm.exception.attempts)),
            ("server_error", 3, 3),
        )

    def test_malformed_tool_call_raises_tool_use_failed(self):
        llm, _, _ = client(
            (
                400,
                {},
                err(
                    "Failed to call a function.",
                    "tool_use_failed",
                    "<function=run_sql {oops",
                ),
            )
        )
        with self.assertRaises(ToolUseFailed) as cm:
            llm.chat([])
        self.assertIn("oops", cm.exception.failed_generation)

    def test_unparseable_success_body(self):
        llm, _, _ = client((200, {}, "<html>gateway</html>"))
        with self.assertRaises(LLMError) as cm:
            llm.chat([])
        self.assertEqual(cm.exception.kind, "bad_response")


if __name__ == "__main__":
    unittest.main()
