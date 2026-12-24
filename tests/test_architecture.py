"""Structure that should stay true: two independent engines and a core without dependencies."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "hollowtrace"


# Modules that extend another tool. That tool loads them, or the user imports them by name.
OPTIONAL = {"pytest_plugin.py": {"pytest"}, "langchain.py": {"langchain_core"}}


def imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name} uses a relative import"
            found.add(node.module or "")
    return found


@pytest.mark.parametrize(
    ("engine", "other"), [("contextloss", "ghostmemory"), ("ghostmemory", "contextloss")]
)
def test_the_engines_do_not_know_each_other(engine: str, other: str) -> None:
    for path in (PACKAGE / engine).rglob("*.py"):
        assert not any(name.startswith(f"hollowtrace.{other}") for name in imports(path)), path


def test_the_package_needs_only_the_standard_library() -> None:
    allowed = {*sys.stdlib_module_names, "hollowtrace"}
    for path in PACKAGE.rglob("*.py"):
        optional = OPTIONAL.get(path.relative_to(PACKAGE).as_posix(), set())
        outside = {name.split(".")[0] for name in imports(path)} - allowed - optional
        assert not outside, f"{path} imports {outside}"


def test_the_core_never_imports_an_optional_module() -> None:
    modules = {f"hollowtrace.{name.removesuffix('.py').replace('/', '.')}" for name in OPTIONAL}
    for path in PACKAGE.rglob("*.py"):
        assert not imports(path) & modules, path


def test_nothing_in_the_package_can_open_a_connection() -> None:
    network = {"socket", "ssl", "http", "urllib", "ftplib", "smtplib", "webbrowser"}
    for path in PACKAGE.rglob("*.py"):
        assert not {name.split(".")[0] for name in imports(path)} & network, path
