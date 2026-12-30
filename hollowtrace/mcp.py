"""Check the tool catalog of a stdio MCP server without running an agent."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hollowtrace.agents.servers import Server, SetupError, discover
from hollowtrace.report import Finding, Problem, Report


def _object_schema(schema: Any) -> bool:
    """Check the outer shape only. Nested JSON Schema keywords are left to the server."""
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return False
    required = schema.get("required", [])
    return (
        isinstance(schema.get("properties", {}), dict)
        and isinstance(required, list)
        and all(isinstance(key, str) for key in required)
        and len(set(required)) == len(required)
    )


def check_server(server: Server, required: Sequence[str], timeout: int) -> Report:
    try:
        entries = discover(server, timeout, inspect_catalog=True)
    except SetupError as failure:
        return Report(
            "mcp", "stdio", errors=(Problem("invalid-target", str(failure), failure.fix),)
        )

    findings: list[Finding] = []
    names: set[str] = set()
    for index, entry in enumerate(entries):
        name = entry["name"]
        path = f"tools[{index}]"
        if not name.strip():
            findings.append(
                Finding(
                    "empty-tool-name",
                    "A tool has no usable name.",
                    "Give each tool a nonempty name.",
                    where={"path": path},
                )
            )
        elif name in names:
            findings.append(
                Finding(
                    "duplicate-tool",
                    "Two tools share a name.",
                    "Give each tool a unique name.",
                    where={"tool": name},
                )
            )
        else:
            names.add(name)
        for key in ("inputSchema", "outputSchema"):
            if key == "outputSchema" and key not in entry:
                continue
            if not _object_schema(entry.get(key)):
                findings.append(
                    Finding(
                        "invalid-tool-schema",
                        f"The tool has a missing or malformed {key}.",
                        "Use type object, a properties object and unique required names.",
                        where={"tool": name, "path": f"{path}.{key}"},
                    )
                )
    for missing in sorted(set(required) - names):
        findings.append(
            Finding(
                "missing-tool",
                "A required tool is missing.",
                "Check the spelling and the server's tool registration.",
                where={"tool": missing},
            )
        )
    if not entries and not required:
        error = Problem(
            "no-tools",
            "The server listed no tools.",
            "Check its configuration and access to the tools.",
        )
        return Report("mcp", "stdio", errors=(error,))
    return Report("mcp", "stdio", findings=tuple(findings), details={"tools": sorted(names)})
