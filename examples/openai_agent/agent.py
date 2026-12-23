"""A small support agent built on the OpenAI SDK. It does not know that Hollowtrace exists."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from openai import OpenAI

MODEL = "gpt-5-mini"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "List all orders of one customer",
            "parameters": {
                "type": "object",
                "properties": {"customer": {"type": "string"}},
                "required": ["customer"],
            },
        },
    }
]


def list_orders(customer: str) -> dict[str, Any]:
    """Stands in for a database query."""
    return {
        "customer": customer,
        "orders": [
            {"order_id": n, "status": "needs_review" if n == 87 else "shipped", "carrier_note": ""}
            for n in range(1, 101)
        ],
    }


def prepare_for_model(result: dict[str, Any]) -> dict[str, Any]:
    """Middleware. Drops a column the model has no use for."""
    orders = [{"order_id": o["order_id"], "status": o["status"]} for o in result["orders"]]
    return {**result, "orders": orders}


def answer(
    client: OpenAI,
    question: str,
    on_tool_result: Callable[[str, str, Any], None] = lambda *_: None,
) -> str:
    """Run the agent until it answers. ``on_tool_result`` sees each raw result first."""
    messages: list[Any] = [{"role": "user", "content": question}]
    while True:
        completion = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        reply = completion.choices[0].message
        messages.append(reply.model_dump(exclude_none=True))
        if not reply.tool_calls:
            return reply.content or ""
        for call in reply.tool_calls:
            result = list_orders(**json.loads(call.function.arguments))
            on_tool_result(call.id, call.function.name, result)
            content = json.dumps(prepare_for_model(result))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
