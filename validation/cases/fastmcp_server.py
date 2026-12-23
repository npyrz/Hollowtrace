"""A small FastMCP server with a typed tool and a response limit, called through its client."""

from __future__ import annotations

from typing import Any

from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware
from fastmcp.server.middleware.response_limiting import ResponseLimitingMiddleware
from mcp import types
from pydantic import BaseModel


class Order(BaseModel):
    order_id: int
    status: str


class Orders(BaseModel):
    region: str
    orders: list[Order]
    total: int
    needs_review: list[int]


class Watch(Middleware):
    """Sits outside the limiter and notes what it produced."""

    def __init__(self, seen: dict[str, Any]) -> None:
        self.seen = seen

    async def on_call_tool(self, context: Any, call_next: Any) -> Any:
        result = await call_next(context)
        self.seen["middleware_text"] = _text(result.content)
        self.seen["middleware_kept_structure"] = result.structured_content is not None
        return result


async def call(tool: str, result: dict[str, Any], limit: int) -> dict[str, Any]:
    """Return ``result`` from a typed tool and note what each layer passed on.

    Two clients ask. FastMCP's own client validates results against the output schema. The
    other one takes the protocol response as it arrives, as clients without validation do.
    """
    seen: dict[str, Any] = {}
    server = FastMCP("orders")
    server.add_middleware(Watch(seen))
    server.add_middleware(ResponseLimitingMiddleware(max_size=limit))

    @server.tool(name=tool)
    def list_orders() -> Orders:
        return Orders.model_validate(result)

    async with Client(server) as client:
        try:
            answer = await client.call_tool(tool)
        except ToolError as error:
            validating = {"text": None, "error": f"server: {_kind(error)}"}
        except RuntimeError as error:
            validating = {"text": None, "error": f"client: {_kind(error)}"}
        else:
            validating = {"text": _text(answer.content), "error": None}

        request = types.CallToolRequest(params=types.CallToolRequestParams(name=tool))
        raw = await client.session.send_request(types.ClientRequest(request), types.CallToolResult)
        error = f"server: {_kind(_text(raw.content))}" if raw.isError else None
        plain = {"text": None if error else _text(raw.content), "error": error}
    return {**seen, "validating_client": validating, "plain_client": plain}


def _text(blocks: Any) -> str:
    return "".join(block.text for block in blocks)


def _kind(error: object) -> str:
    """Name the protocol error without quoting any data."""
    known = ("no structured output returned", "did not return structured content")
    return "no structured result" if any(text in str(error) for text in known) else "other error"
