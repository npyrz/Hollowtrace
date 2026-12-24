"""Stands between Claude Code and an MCP server, and writes down every tool call.

Claude Code starts this file by itself, as ``python -I proxy.py spec.json``, so it imports nothing
but the standard library. Every line passes through as it is.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any


def start(spec: dict[str, Any], **options: Any) -> subprocess.Popen[bytes]:
    """Start the MCP server that a spec describes, with pipes for its input and output."""
    environment = os.environ | spec["env"]
    program = shutil.which(spec["command"], path=environment.get("PATH")) or spec["command"]
    return subprocess.Popen(
        [program, *spec["args"]],
        cwd=spec["cwd"],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        **options,
    )


def pipes(server: subprocess.Popen[bytes]) -> tuple[IO[bytes], IO[bytes]]:
    if server.stdin is None or server.stdout is None:
        raise ValueError("start() opens both")
    return server.stdin, server.stdout


def kill(process: subprocess.Popen[Any], *, group: bool = False) -> None:
    """Stop a process and what it started. ``group`` says that it leads a process group."""
    if sys.platform == "win32":
        # A command such as npx is a script here. Killing only that would leave the server running.
        taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", "taskkill.exe")
        command = [str(taskkill), "/T", "/F", "/PID", str(process.pid)]
        subprocess.run(command, capture_output=True, check=False)
    elif group:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        process.kill()


def stop(server: subprocess.Popen[bytes], *, group: bool = False) -> None:
    """A server ends when its input does. One that does not is killed."""
    with contextlib.suppress(OSError):
        if server.stdin is not None:
            server.stdin.close()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        kill(server, group=group)
        server.wait()


class Log:
    """One JSON object per line: a call that reached the server, and later its answer."""

    def __init__(self, file: Path) -> None:
        self._file = file
        self._open: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def asked(self, line: bytes) -> None:
        for message in _messages(line):
            if message.get("method") == "tools/call":
                call = message["params"]
                known = {
                    "tool": call["name"],
                    "call_id": (call.get("_meta") or {}).get("claudecode/toolUseId"),
                }
                with self._lock:
                    self._open[json.dumps(message["id"])] = known
                    self._write(known)

    def answered(self, line: bytes) -> None:
        for message in _messages(line):
            if "method" in message:
                continue  # a request of the server, whose IDs are its own
            with self._lock:
                if known := self._open.pop(json.dumps(message.get("id")), None):
                    self._write({**known, "answer": message.get("result")})

    def _write(self, entry: dict[str, Any]) -> None:
        with self._file.open("a", encoding="utf-8") as out:
            out.write(json.dumps(entry) + "\n")


def _messages(line: bytes) -> list[dict[str, Any]]:
    value = json.loads(line)
    return [m for m in (value if isinstance(value, list) else [value]) if isinstance(m, dict)]


def _forward(source: IO[bytes], target: IO[bytes], look: Callable[[bytes], None]) -> None:
    for line in source:
        # Before it is sent on, so that a result is in the log before anyone can use it. What
        # cannot be read is missing there, and the check then says that it is incomplete.
        with contextlib.suppress(Exception):
            look(line)
        try:
            target.write(line)
            target.flush()
        except (OSError, ValueError):
            return


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    log = Log(Path(spec["log"]))
    server = start(spec)
    given, returned = pipes(server)

    def end(*_: Any) -> None:
        kill(server)
        os._exit(1)

    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, end)

    def forth() -> None:
        _forward(sys.stdin.buffer, given, log.asked)
        stop(server)

    back = threading.Thread(
        target=_forward, args=(returned, sys.stdout.buffer, log.answered), daemon=True
    )
    back.start()
    threading.Thread(target=forth, daemon=True).start()
    code = server.wait()
    back.join(timeout=5)
    # The other thread may still wait for input, and a normal exit would wait for that thread.
    os._exit(code if 0 <= code < 256 else 1)


if __name__ == "__main__":
    main()
