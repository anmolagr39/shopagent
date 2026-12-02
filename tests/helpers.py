"""Test doubles. ScriptedLLM replays canned model turns, so the whole agent runs offline."""

import json

from agent.llm import LLMResponse, ToolCall

_counter = [0]


def call(name, **args):
    _counter[0] += 1
    return ToolCall(f"call_{_counter[0]}", name, json.dumps(args))


def turn(*calls, content=None, tokens=(100, 20), finish="tool_calls", latency=5):
    """One scripted model response."""
    return LLMResponse(
        content,
        None,
        list(calls),
        {
            "prompt_tokens": tokens[0],
            "completion_tokens": tokens[1],
            "total_tokens": sum(tokens),
        },
        finish,
        latency,
        "scripted-model",
    )


class ScriptedLLM:
    def __init__(self, turns):
        self.turns, self.seen, self.tools_seen = list(turns), [], []

    def chat(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        self.tools_seen.append(tools)
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
