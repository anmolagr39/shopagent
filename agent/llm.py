"""Thin client for Groq's OpenAI-compatible chat API. Standard library only.

Error handling lives here so the agent loop stays simple:
  429 rate limit   -> wait for the server's Retry-After, shared across threads, then retry
  5xx / timeouts   -> exponential backoff, then retry
  daily quota      -> fail at once (waiting would take hours)
  401 / 403        -> fail at once with a clear message
  400 tool_use_failed -> raise ToolUseFailed; the agent loop shows the model its mistake
Every attempt is recorded in `attempts` so the run log shows retries.
"""

import json
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_WAIT_S = 90.0  # longer than this and a retry is pointless


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string exactly as the model produced it


@dataclass
class LLMResponse:
    content: str | None
    reasoning: str | None
    tool_calls: list
    usage: dict  # prompt_tokens, completion_tokens, total_tokens
    finish_reason: str | None
    latency_ms: int  # includes retries and waits
    model: str
    attempts: list = field(default_factory=list)  # one dict per failed attempt


class LLMError(Exception):
    def __init__(self, kind, message, attempts=None):
        super().__init__(f"{kind}: {message}")
        self.kind, self.message, self.attempts = kind, message, attempts or []


class ToolUseFailed(LLMError):
    """The model produced a malformed tool call and the API rejected it."""

    def __init__(self, message, failed_generation, attempts=None):
        super().__init__("tool_use_failed", message, attempts)
        self.failed_generation = failed_generation


def _http_post(url, headers, payload, timeout):
    """Returns (status, lower-cased headers, body text). HTTP errors are returned, not raised."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (
                r.status,
                {k.lower(): v for k, v in r.headers.items()},
                r.read().decode("utf-8", "replace"),
            )
    except urllib.error.HTTPError as e:
        return (
            e.code,
            {k.lower(): v for k, v in e.headers.items()},
            e.read().decode("utf-8", "replace"),
        )


class GroqLLM:
    """Safe to share between threads: the only shared state is the rate-limit cooldown, behind a lock."""

    def __init__(
        self,
        api_key,
        model,
        reasoning_effort=None,
        timeout_s=60.0,
        max_retries=5,
        post=_http_post,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.api_key, self.model, self.reasoning_effort = (
            api_key,
            model,
            reasoning_effort,
        )
        self.timeout_s, self.max_retries = timeout_s, max_retries
        self._post, self._sleep, self._clock = post, sleep, clock
        self._lock = threading.Lock()
        self._cooldown_until = 0.0

    # ---- shared cooldown: when ANY worker is rate limited, ALL workers pause
    def _set_cooldown(self, seconds):
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, self._clock() + seconds)

    def _wait_cooldown(self):
        with self._lock:
            remaining = self._cooldown_until - self._clock()
        if remaining > 0:
            self._sleep(remaining)

    @staticmethod
    def _backoff(attempt):
        return min(30.0, 2.0**attempt) * random.uniform(0.75, 1.25)

    def chat(self, messages, tools=None) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": 4096,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "required"
            if len(tools) == 1:
                function = tools[0].get("function")
                if isinstance(function, dict) and function.get("name"):
                    payload["tool_choice"] = {
                        "type": "function",
                        "function": {"name": function["name"]},
                    }
        if self.reasoning_effort and self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "shop-sql-agent/1.0",
        }  # some CDNs reject the default urllib agent
        attempts, t_start = [], self._clock()

        for attempt in range(1, self.max_retries + 1):
            self._wait_cooldown()
            try:
                status, resp_headers, body = self._post(
                    URL, headers, payload, self.timeout_s
                )
            except (
                TimeoutError,
                OSError,
            ) as e:  # URLError, connection reset, socket timeout
                attempts.append({"attempt": attempt, "error": f"network: {e}"})
                if attempt == self.max_retries:
                    raise LLMError("network", str(e), attempts) from None
                self._sleep(self._backoff(attempt))
                continue

            if status == 200:
                return self._parse(
                    body, int((self._clock() - t_start) * 1000), attempts
                )

            message, code, failed = _parse_error(body)
            attempts.append(
                {"attempt": attempt, "status": status, "error": message[:300]}
            )
            if status == 429:
                if "per day" in message.lower():
                    raise LLMError("daily_quota", message, attempts)
                wait = _retry_after(resp_headers) or self._backoff(attempt)
                if wait > MAX_WAIT_S:
                    raise LLMError(
                        "rate_limited",
                        f"server asked to wait {wait:.0f}s: {message}",
                        attempts,
                    )
                attempts[-1]["wait_s"] = round(wait, 2)
                if attempt == self.max_retries:
                    raise LLMError("rate_limited", message, attempts)
                self._set_cooldown(wait)  # loop top sleeps for everyone
                continue
            if status >= 500:
                if attempt == self.max_retries:
                    raise LLMError("server_error", f"{status}: {message}", attempts)
                self._sleep(self._backoff(attempt))
                continue
            if status in (401, 403):
                raise LLMError(
                    "auth", f"{status}: {message} (check GROQ_API_KEY)", attempts
                )
            if status == 400 and code == "tool_use_failed":
                raise ToolUseFailed(message, failed, attempts)
            raise LLMError("bad_request", f"{status}: {message}", attempts)
        raise LLMError("unknown", "retries exhausted", attempts)  # pragma: no cover

    def _parse(self, body, latency_ms, attempts) -> LLMResponse:
        try:
            data = json.loads(body)
            choice = data["choices"][0]
            msg = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError(
                "bad_response", f"unexpected response body: {body[:200]}", attempts
            ) from None
        calls = [
            ToolCall(
                c["id"], c["function"]["name"], c["function"].get("arguments") or ""
            )
            for c in (msg.get("tool_calls") or [])
        ]
        u = data.get("usage") or {}
        usage = {
            "prompt_tokens": u.get("prompt_tokens", 0),
            "completion_tokens": u.get("completion_tokens", 0),
            "total_tokens": u.get("total_tokens", 0),
        }
        return LLMResponse(
            msg.get("content"),
            msg.get("reasoning"),
            calls,
            usage,
            choice.get("finish_reason"),
            latency_ms,
            data.get("model", self.model),
            attempts,
        )


def _parse_error(body):
    try:
        err = json.loads(body).get("error", {})
        return (
            str(err.get("message", body))[:500],
            err.get("code"),
            err.get("failed_generation"),
        )
    except (ValueError, AttributeError):
        return body[:500], None, None


def _retry_after(headers):
    try:
        return float(headers.get("retry-after", ""))
    except ValueError:
        return None
