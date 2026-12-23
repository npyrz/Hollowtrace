"""Small builders shared by the tests."""

from __future__ import annotations

import json
from typing import Any

from hollowtrace import ContextPolicy, ContextRecorder, Report


def chat(*outputs: tuple[str, str], calls: list[str] | None = None) -> dict[str, Any]:
    """An OpenAI Chat Completions body carrying the given ``(call_id, content)`` outputs."""
    call_ids = calls if calls is not None else [call_id for call_id, _ in outputs]
    return {
        "model": "example",
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": c, "type": "function", "function": {"name": "t", "arguments": "{}"}}
                    for c in call_ids
                ],
            },
            *({"role": "tool", "tool_call_id": c, "content": text} for c, text in outputs),
        ],
    }


def compare_once(raw: Any, sent: Any, policy: ContextPolicy | None = None) -> Report:
    """Record one result and one request, then check. ``sent`` is serialized unless text."""
    recorder = ContextRecorder()
    recorder.tool_result("c1", raw, tool="lookup")
    recorder.request(chat(("c1", sent if isinstance(sent, str) else json.dumps(sent))))
    return recorder.check(policy)


def codes(report: Report) -> list[tuple[str, str, int]]:
    """The findings of a report as ``(code, path, count)``."""
    return [(f.code, f.where["path"], f.count) for f in report.findings]
