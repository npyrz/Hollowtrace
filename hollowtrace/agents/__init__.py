"""The commands for coding agents.

Each runs the agent that is installed here once, with a proxy in front of one MCP server, and
compares what the server returned with what the agent shows of the model's input.
"""

from __future__ import annotations

from hollowtrace.agents import claude

AGENTS = {"claude": claude.AGENT}
