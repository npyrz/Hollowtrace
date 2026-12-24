"""Checks on the built package: what is in it, and whether it works away from this repository."""

from __future__ import annotations

import atexit
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import venv
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


class StepFailed(Exception):
    """A check ran and did not pass."""


class CannotRun(Exception):
    """A check could not run, so nothing is known about it."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise StepFailed(message)


# Running things --------------------------------------------------------------------------------


@contextmanager
def outside() -> Iterator[Path]:
    """A temporary directory that is not inside this repository."""
    with tempfile.TemporaryDirectory(prefix="hollowtrace-", ignore_cleanup_errors=True) as name:
        folder = Path(name).resolve()
        if folder.is_relative_to(ROOT):
            raise CannotRun("the temporary directory is inside the repository")
        yield folder


def run(
    command: Sequence[str | Path], cwd: Path, *, expect: int
) -> subprocess.CompletedProcess[str]:
    """Run a command away from the repository and require its exact exit code."""
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "COV_"))}
    environment |= {"PYTHONUTF8": "1", "NO_COLOR": "1"}
    words = [str(word) for word in command]
    done = subprocess.run(
        words, cwd=cwd, env=environment, capture_output=True, encoding="utf-8", check=False
    )
    shown = " ".join([Path(words[0]).stem, *words[1:]])
    if done.returncode != expect:
        print(done.stdout, done.stderr, sep="\n")
        raise StepFailed(f"{shown!r} exited with {done.returncode}, expected {expect}")
    print(f"   exit {done.returncode}  {shown}", flush=True)
    return done


@functools.cache
def _distributions() -> tuple[Path, Path]:
    """Build the source distribution, then the wheel from it. Once per run."""
    folder = Path(tempfile.mkdtemp(prefix="hollowtrace-dist-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    command = [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(folder), str(ROOT)]
    done = subprocess.run(command, capture_output=True, encoding="utf-8", check=False)
    if done.returncode != 0:
        print(done.stdout, done.stderr, sep="\n")
        raise CannotRun("the package could not be built")
    [wheel], [source] = folder.glob("*.whl"), folder.glob("*.tar.gz")
    return wheel, source


def _new_environment(folder: Path) -> tuple[Path, Path]:
    """An empty virtual environment. Returns its interpreter and its scripts folder."""
    venv.create(folder, with_pip=True)
    scripts = folder / ("Scripts" if os.name == "nt" else "bin")
    return scripts / ("python.exe" if os.name == "nt" else "python"), scripts


def _install_wheel(folder: Path) -> tuple[Path, Path]:
    """A new environment that holds the built wheel and nothing from this repository."""
    wheel, _ = _distributions()
    python, scripts = _new_environment(folder / "env")
    pip = [python, "-m", "pip", "--disable-pip-version-check", "install", "-q", "--no-index"]
    run([*pip, wheel], folder, expect=0)
    where = "import hollowtrace; print(hollowtrace.__file__)"
    location = Path(run([python, "-c", where], folder, expect=0).stdout.strip()).resolve()
    require(location.is_relative_to(folder / "env"), "the source tree was imported instead")
    return python, scripts


def snippets(markdown: str) -> dict[str, str]:
    """The Python files that a page shows. A block starts with its file name in a comment."""
    files: dict[str, str] = {}
    pattern = r"^```python\n(# (\w+\.py)(?:, continued)?\n.*?)^```$"
    for block in re.finditer(pattern, markdown, flags=re.DOTALL | re.MULTILINE):
        files[block[2]] = f"{files[block[2]]}\n\n{block[1]}" if block[2] in files else block[1]
    return files


# Checks ----------------------------------------------------------------------------------------


def fresh_checkout() -> None:
    """The first command in the README works in a new clone with nothing installed."""
    with outside() as folder:
        python, _ = _new_environment(folder / "empty")
        clone = folder / "clone"
        for file in repository_files():
            target = clone / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / file, target)
        shown = run([python, "-m", "hollowtrace", "demo"], clone, expect=0).stdout
        require("60 of 100 records never reached the model request" in shown, "demo output changed")
        require("came back" in shown, "demo output changed")


def repository_files() -> list[Path]:
    """What a clone would contain: tracked files plus new ones that are not ignored."""
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8", check=False)
        names = done.stdout.split("\0") if done.returncode == 0 else []
    except OSError:
        names = []
    if any(names):
        return [Path(name) for name in names if name and (ROOT / name).is_file()]
    # Not a Git checkout, for example an unpacked source distribution.
    files = [path.relative_to(ROOT) for path in ROOT.rglob("*") if path.is_file()]
    return [
        file
        for file in files
        if not any(part.startswith((".", "venv", "__pycache__")) for part in file.parts)
    ]


def package_contents() -> None:
    """The wheel holds the package. The source archive holds only files of this repository."""
    wheel, source = _distributions()
    package = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "hollowtrace").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        info = {name for name in names if ".dist-info/" in name}
        metadata = Parser().parsestr(
            archive.read(next(n for n in info if n.endswith("/METADATA"))).decode()
        )
    require(names - info == package, f"unexpected wheel contents: {(names - info) ^ package}")
    require(any(name.endswith("licenses/LICENSE") for name in info), "the wheel has no license")
    page = str(metadata.get_payload())
    relative = re.findall(r'\]\((?!https?://|#)[^)\s]+\)|src(?:set)?="(?!https?://)[^"]+"', page)
    require("# Hollowtrace" in page, "the package page has no README")
    require(not relative, f"links that would break on the package page: {relative}")
    needed = metadata.get_all("Requires-Dist") or []
    require(all("extra ==" in line for line in needed), "the core must not need other packages")
    print(f"   {wheel.name}: {len(package)} package files, no dependencies")

    with tarfile.open(source) as archive:
        files = {member.name.partition("/")[2] for member in archive if member.isfile()}
    known = {file.as_posix() for file in repository_files()} | {"PKG-INFO", ".gitignore"}
    require(files <= known, f"not from this repository: {sorted(files - known)}")
    for wanted in (
        "LICENSE",
        "README.md",
        "CHANGELOG.md",
        "scripts/check.py",
        "tests/conftest.py",
        "examples/README.md",
        "docs/reports.md",
        "validation/sources.json",
    ):
        require(wanted in files, f"the source archive has no {wanted}")
    print(f"   {source.name}: {len(files)} files, all from this repository")


OFFLINE = """
import runpy, sys

def refuse(event, arguments):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise SystemExit("the core tried to use the network")

sys.addaudithook(refuse)
sys.argv = ["hollowtrace", *sys.argv[1:]]
runpy.run_module("hollowtrace", run_name="__main__")
"""


def installed_package() -> None:
    """The wheel works in an empty environment, outside this repository and without network."""
    with outside() as folder:
        python, scripts = _install_wheel(folder)
        offline = folder / "offline.py"
        offline.write_text(OFFLINE, encoding="utf-8")
        command = scripts / "hollowtrace"
        run([command, "--version"], folder, expect=0)
        run([command, "demo"], folder, expect=0)
        demo = json.loads(run([python, offline, "demo", "--json"], folder, expect=0).stdout)
        require(demo["demo_succeeded"] and len(demo["runs"]) == 4, "the demo did not succeed")

        rows = [{"id": n, "ok": True} for n in range(1, 6)]
        for name, value in (
            ("result.json", rows),
            ("clean.json", _request(json.dumps(rows))),
            ("broken.json", _request(json.dumps(rows[:3]))),
            ("unreadable.json", {"no": "messages"}),
        ):
            (folder / name).write_text(json.dumps(value), encoding="utf-8")
        for name, code, status in (
            ("clean.json", 0, "clean"),
            ("broken.json", 1, "violation"),
            ("unreadable.json", 2, "incomplete"),
        ):
            pair = ["contextloss", "--result", "result.json", "--request", name, "--json"]
            report = json.loads(run([command, *pair], folder, expect=code).stdout)
            require(report["status"] == status, f"{name} was reported as {report['status']}")

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for name, code in snippets(readme).items():
            (folder / name).write_text(code, encoding="utf-8")
        run([python, offline, "contextloss", "check_orders.py:run"], folder, expect=1)
        check = [python, offline, "ghostmemory", "--scenario", "backup-restore"]
        run([*check, "check_memory.py:Store"], folder, expect=1)
        run([*check, "check_memory.py:FixedStore"], folder, expect=0)


def _request(content: str) -> dict[str, Any]:
    call = {"id": "c1", "type": "function", "function": {"name": "rows", "arguments": "{}"}}
    return {
        "model": "any",
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": content},
        ],
    }


@dataclass(frozen=True)
class Example:
    """A documented example, a one-line regression in it and what the check must then say."""

    folder: str
    command: str
    file: str
    line: str
    regression: str
    finding: tuple[str, int]


EXAMPLES = (
    Example(
        "openai_agent",
        "hollowtrace contextloss check_context.py:run --config hollowtrace.toml",
        "agent.py",
        'for o in result["orders"]]',
        'for o in result["orders"][:40]]',
        ("missing-record", 60),
    ),
    Example(
        "sqlite_memory",
        "hollowtrace ghostmemory check_memory.py:open_store",
        "memory_store.py",
        "        self._apply_deletions()\n\n    def remember",
        "\n    def remember",
        ("memory-revived", 1),
    ),
)


STORE_EXAMPLES = (
    Example(
        "chroma_memory",
        "hollowtrace ghostmemory check_memory.py:open_store "
        "--scenario backup-restore --scenario delayed-update",
        "memory_store.py",
        "        self._apply_deletions()\n\n    def remember",
        "\n    def remember",
        ("memory-revived", 1),
    ),
    Example(
        "mem0_memory",
        "hollowtrace ghostmemory check_memory.py:open_store "
        "--scenario backup-restore --scenario shared-deletion --scenario separate-users",
        "memory_store.py",
        "        self._apply_deletions()\n\n    def remember",
        "\n    def remember",
        ("memory-revived", 1),
    ),
    Example(
        "pgvector_memory",
        "hollowtrace ghostmemory check_memory.py:open_store "
        "--scenario backup-restore --scenario shared-deletion --scenario separate-users",
        "memory_store.py",
        '"DELETE FROM memories WHERE id IN (SELECT id FROM deleted)"',
        '"DELETE FROM memories WHERE text IN (SELECT text FROM memories NATURAL JOIN deleted)"',
        ("other-user-memory-lost", 1),
    ),
)


def broken_example(example: Example, folder: Path) -> Path:
    """Copy an example into a folder and put its regression in."""
    copy = folder / example.folder
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "examples" / example.folder, copy, ignore=ignore)
    file = copy / example.file
    original = file.read_text(encoding="utf-8")
    require(original.count(example.line) == 1, f"{example.file} no longer has that line")
    file.write_text(original.replace(example.line, example.regression), encoding="utf-8")
    return copy


def store_examples() -> None:
    """The examples with Chroma, Mem0 and pgvector, which need more than the dev extra."""
    needed = ("chromadb", "mem0", "pgvector", "psycopg")
    if missing := [name for name in needed if importlib.util.find_spec(name) is None]:
        raise CannotRun(f"{', '.join(missing)} missing: python -m pip install -e '.[dev,stores]'")
    if not os.environ.get("TEST_POSTGRES_URL"):
        raise CannotRun("TEST_POSTGRES_URL must name a Postgres server for tests, with pgvector")
    example_regressions(STORE_EXAMPLES)


def example_regressions(examples: Sequence[Example] = EXAMPLES) -> None:
    """Each example passes, fails after a one-line regression and passes again when fixed.

    Hollowtrace is installed from the wheel into a new environment and called by its command.
    The libraries are borrowed from the environment that runs this script.
    """
    workflow = (ROOT / "examples" / "ci" / "hollowtrace.yml").read_text(encoding="utf-8")
    guide = (ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    with outside() as folder:
        python, scripts = _install_wheel(folder)
        own = "import sysconfig; print(sysconfig.get_path('purelib'))"
        packages = Path(run([python, "-c", own], folder, expect=0).stdout.strip())
        borrowed = sysconfig.get_path("purelib")
        (packages / "borrowed.pth").write_text(f"{borrowed}\n", encoding="utf-8")
        for example in examples:
            require(example.command in workflow, f"the CI example does not run {example.folder}")
            require(example.command in guide, f"the guide does not show {example.folder}")
            command = [scripts / "hollowtrace", *example.command.split()[1:]]
            copy = broken_example(example, folder)
            file = copy / example.file
            broken = file.read_text(encoding="utf-8")
            original = (ROOT / "examples" / example.folder / example.file).read_text("utf-8")

            file.write_text(original, encoding="utf-8")
            run(command, copy, expect=0)
            file.write_text(broken, encoding="utf-8")
            report = json.loads(run([*command, "--json"], copy, expect=1).stdout)
            findings = [(f["code"], f["count"]) for f in report["findings"]]
            require(findings == [example.finding], f"expected {example.finding}, got {findings}")
            require(not report["errors"], "the broken example also reported errors")
            file.write_text(original, encoding="utf-8")
            run(command, copy, expect=0)
