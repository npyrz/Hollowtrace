"""A small MCP server with one tool. Ordinary application code that never imports Hollowtrace."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any

TOOL = {
    "name": "list_orders",
    "description": "List all orders of a region, EU or US.",
    "inputSchema": {
        "type": "object",
        "properties": {"region": {"type": "string"}},
        "required": ["region"],
    },
}


def list_orders(region: str) -> list[dict[str, Any]]:
    """60 synthetic orders. Every seventh is refunded."""
    return [
        {"order_id": f"{region}-{n:04}", "status": "open" if n % 7 else "refunded", "total": 3 * n}
        for n in range(1, 61)
    ]


def prepare_for_model(orders: list[dict[str, Any]]) -> str:
    return json.dumps(orders)


def answer(method: str, params: dict[str, Any], on_result: Callable[..., None]) -> dict[str, Any]:
    if method == "initialize":
        return {
            "protocolVersion": params["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "shop", "version": "1"},
        }
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call":
        orders = list_orders(**params["arguments"])
        on_result(params["name"], params["arguments"], orders)
        return {"content": [{"type": "text", "text": prepare_for_model(orders)}]}
    return {}


def serve(on_result: Callable[..., None] = lambda *_: None) -> None:
    """Speak MCP over stdin and stdout, one JSON message per line."""
    for line in sys.stdin:
        message = json.loads(line)
        if "id" in message:  # anything else is a notification and needs no reply
            result = answer(message["method"], message.get("params") or {}, on_result)
            print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)


if __name__ == "__main__":
    serve()
