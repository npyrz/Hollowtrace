"""Styling that degrades well: no color in pipes, ASCII where Unicode cannot be printed."""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TextIO

_UNICODE = {
    "ok": "✓", "bad": "✗", "unsure": "?", "found": "●", "absent": "○",
    "to": "→", "from": "←", "dash": "–", "bar": "█", "dot": "·",
}  # fmt: skip
_ASCII = {
    "ok": "+", "bad": "x", "unsure": "?", "found": "*", "absent": "o",
    "to": "->", "from": "<-", "dash": "-", "bar": "#", "dot": "-",
}  # fmt: skip


def printable(text: str) -> str:
    """One line without control characters.

    Names and IDs come from a model or a trace file. They must not move the cursor, change the
    window title or give a CI system a command. GitHub Actions runs ``##[name]`` anywhere in a
    line, and ``::name::`` at the start of one.
    """
    line = "".join(
        char
        if char.isprintable()
        else " "
        if char.isspace()
        else char.encode("unicode_escape").decode("ascii")
        for char in text
    )
    return line.replace("##[", "# #[")


@dataclass(frozen=True, slots=True)
class Terminal:
    """How to print for one output stream."""

    color: bool = False
    unicode: bool = False
    width: int = 80

    @classmethod
    def for_stream(cls, stream: TextIO, environ: Mapping[str, str] | None = None) -> Terminal:
        env = os.environ if environ is None else environ
        width = min(max(shutil.get_terminal_size((88, 24)).columns, 60), 100)
        return cls(_wants_color(stream, env), _can_print_unicode(stream), width)

    def sign(self, name: str) -> str:
        return (_UNICODE if self.unicode else _ASCII)[name]

    def _style(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color and text else text

    def bold(self, text: str) -> str:
        return self._style("1", text)

    def dim(self, text: str) -> str:
        return self._style("2", text)

    def red(self, text: str) -> str:
        return self._style("31", text)

    def green(self, text: str) -> str:
        return self._style("32", text)

    def yellow(self, text: str) -> str:
        return self._style("33", text)

    def cyan(self, text: str) -> str:
        return self._style("36", text)

    def labelled(self, label: str, text: str, *, indent: int = 4, column: int = 8) -> str:
        """A dim label followed by text that wraps under itself."""
        lead = indent + column
        width = max(self.width - lead, 30)
        lines = textwrap.wrap(printable(text), width, break_on_hyphens=False) or [""]
        # Wrapping may put "::" at the start of a line, and spaces before it do not count.
        lines = [f"\\{line}" if line.startswith("::") else line for line in lines]
        first = " " * indent + self.dim(f"{label:<{column}}") + lines[0]
        return "\n".join([first, *(" " * lead + line for line in lines[1:])])


def _wants_color(stream: TextIO, env: Mapping[str, str]) -> bool:
    """NO_COLOR always wins. FORCE_COLOR helps CI logs that render ANSI codes."""
    if env.get("NO_COLOR"):
        return False
    if env.get("FORCE_COLOR"):
        return True
    if env.get("TERM") == "dumb" or not stream.isatty():
        return False
    return sys.platform != "win32" or _enable_windows_ansi()


def _can_print_unicode(stream: TextIO) -> bool:
    try:
        "".join(_UNICODE.values()).encode(getattr(stream, "encoding", None) or "ascii")
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _enable_windows_ansi() -> bool:
    """Turn on ANSI handling in older Windows consoles. Newer terminals already have it."""
    if sys.platform != "win32":
        return True
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
