"""The Python side of ``hollowtrace claude``. The code is in :mod:`hollowtrace.agents`."""

from __future__ import annotations

from collections.abc import Sequence

from hollowtrace.agents import claude
from hollowtrace.agents.claude import ask, find_server
from hollowtrace.agents.common import Answer, find_program
from hollowtrace.agents.common import check_answer as _check_answer
from hollowtrace.agents.servers import Server, SetupError, Tool, list_tools
from hollowtrace.agents.servers import allowed_tools as _allowed_tools
from hollowtrace.contextloss import ContextPolicy
from hollowtrace.report import Report

__all__ = [
    "Answer",
    "Server",
    "SetupError",
    "allowed_tools",
    "ask",
    "check_answer",
    "find_claude",
    "find_server",
    "list_tools",
]


def allowed_tools(tools: Sequence[Tool], chosen: Sequence[str]) -> list[str]:
    """The tools that Claude may use: the ones that were named, or those that only read."""
    return _allowed_tools(tools, chosen, "Claude")


def check_answer(answer: Answer, policy: ContextPolicy, target: str) -> Report:
    return _check_answer(answer, policy, target, claude.AGENT)


def find_claude() -> str:
    return find_program(claude.AGENT)
