"""Exercise the installed Hollowtrace release against pinned stdio servers on macOS/Linux."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BIN = Path(sys.executable).parent
NODE = BIN.parents[1] / "node_modules" / ".bin"
MISSING = "hollowtrace_absent_tool"
SERVERS = {
    "Filesystem": ("list_directory", NODE / "mcp-server-filesystem", "data"),
    "Memory": ("create_entities", NODE / "mcp-server-memory"),
    "Sequential Thinking": ("sequentialthinking", NODE / "mcp-server-sequential-thinking"),
    "Everything": ("echo", NODE / "mcp-server-everything", "stdio"),
    "Playwright": ("browser_click", NODE / "playwright-mcp", "--isolated", "--headless"),
    "Chrome DevTools": (
        "click",
        NODE / "chrome-devtools-mcp",
        "--isolated",
        "--headless",
        "--no-usage-statistics",
        "--no-performance-crux",
    ),
    "Git": ("git_status", BIN / "mcp-server-git", "--repository", "repo"),
    "Time": ("get_current_time", BIN / "mcp-server-time", "--local-timezone", "UTC"),
}


def check(name: str, *command: str | Path, required: str = "", missing: bool = False) -> list[str]:
    with tempfile.TemporaryDirectory() as folder:
        env = {"PATH": os.environ["PATH"], "HOME": folder, "CI": "1"}
        if name == "Filesystem":
            (Path(folder) / "data").mkdir()
        if name == "Git":
            subprocess.run(["git", "init", "-q", "repo"], cwd=folder, env=env, check=True)
        args = ["--require-tool", required] if required else []
        run = subprocess.run(
            [BIN / "hollowtrace", "mcp", "--json", "--timeout", "15", *args, "--", *command],
            cwd=folder,
            env=env,
            capture_output=True,
            timeout=25,
            check=False,
        )
    report = json.loads(run.stdout)
    expected = int(missing)
    findings = [(f["code"], f["where"].get("tool")) for f in report["findings"]]
    if (
        report["hollowtrace_version"] != "0.5.0"
        or report["check"] != "mcp"
        or report["errors"]
        or run.returncode != expected
        or report["exit_code"] != expected
        or report["status"] != ("violation" if expected else "clean")
        or findings != ([("missing-tool", required)] if expected else [])
    ):
        raise RuntimeError(f"{name} {required!r}: unexpected result {report}")
    return report["details"]["tools"]


def main() -> None:
    results = {}
    for name, (required, *command) in SERVERS.items():
        tools = check(name, *command)
        if required not in tools or MISSING in tools:
            raise RuntimeError(f"{name}: control names no longer match the catalog")
        for tool in (required, MISSING):
            if check(name, *command, required=tool, missing=tool == MISSING) != tools:
                raise RuntimeError(f"{name}: inconsistent catalog across launches")
        results[name] = {"required": required, "tools": tools}
        print(f"{name}: {len(tools)} tools, all three checks passed", file=sys.stderr)
    pdf = "browser_pdf_save"
    _, *playwright = SERVERS["Playwright"]
    before = check("Playwright", *playwright, required=pdf, missing=True)
    after = check("Playwright", *playwright, "--caps", "pdf", required=pdf)
    if before != results["Playwright"]["tools"] or after != sorted([*before, pdf]):
        raise RuntimeError("Playwright: unexpected change when enabling PDF support")
    print("Playwright: missing-tool before --caps pdf, clean after", file=sys.stderr)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
