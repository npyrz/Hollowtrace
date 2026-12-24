"""The documentation is part of the product: its code runs and its links work."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import render_docs
import yaml
from release import repository_files, snippets

from hollowtrace.contextloss import load_policy
from hollowtrace.contextloss.messages import FINDING_CODES

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(ROOT / file for file in repository_files() if file.suffix == ".md")
README = (ROOT / "README.md").read_text(encoding="utf-8")
INTEGRATION = (ROOT / "docs" / "integration.md").read_text(encoding="utf-8")
REPORTS = (ROOT / "docs" / "reports.md").read_text(encoding="utf-8")

FACTS = ("--fact", "order=A-1042", "--fact", "call=call me")


def cli(folder: Path, *arguments: str) -> tuple[int, dict[str, Any]]:
    command = [sys.executable, "-m", "hollowtrace", *arguments, "--json"]
    done = subprocess.run(command, cwd=folder, capture_output=True, encoding="utf-8", check=False)
    return done.returncode, json.loads(done.stdout)


def write(folder: Path, markdown: str, *changes: tuple[str, str]) -> None:
    for name, code in snippets(markdown).items():
        for old, new in changes:
            code = code.replace(old, new)
        (folder / name).write_text(code, encoding="utf-8")


def codes(report: dict[str, Any]) -> list[tuple[str, int]]:
    return [(finding["code"], finding["count"]) for finding in report["findings"]]


# The README ------------------------------------------------------------------------------------


def test_the_readme_checks_fail_as_shown(tmp_path: Path) -> None:
    write(tmp_path, README)
    exit_code, report = cli(tmp_path, "contextloss", "check_orders.py:run")
    assert (exit_code, codes(report)) == (1, [("missing-record", 60)])
    exit_code, report = cli(tmp_path, "contextloss", "check_refund.py:run")
    assert (exit_code, codes(report)) == (1, [("missing-argument", 1)])
    exit_code, report = cli(tmp_path, "contextloss", "check_summary.py:run", *FACTS)
    assert (exit_code, codes(report)) == (1, [("missing-fact", 2)])
    backup = ("--scenario", "backup-restore")
    exit_code, report = cli(tmp_path, "ghostmemory", "check_memory.py:Store", *backup)
    assert (exit_code, codes(report)) == (1, [("memory-revived", 1)])


def test_the_readme_fixes_work(tmp_path: Path) -> None:
    assert README.count("json.dumps(orders[:40])},") == 1
    write(tmp_path, README, ("json.dumps(orders[:40])", "json.dumps(orders)"))
    fixed = README.replace('refund(arguments["order_id"])', "refund(**arguments)")
    assert fixed != README
    (tmp_path / "check_refund.py").write_text(snippets(fixed)["check_refund.py"], encoding="utf-8")
    exit_code, report = cli(tmp_path, "contextloss", "check_refund.py:run")
    assert (exit_code, report["status"]) == (0, "clean")
    kept = README.replace("asked about a delivery", "asked us to call me about A-1042")
    assert kept != README
    (tmp_path / "check_summary.py").write_text(snippets(kept)["check_summary.py"], encoding="utf-8")
    assert cli(tmp_path, "contextloss", "check_summary.py:run", *FACTS)[0] == 0
    workflow = re.search(r"^```yaml\n(.*?)^```", README, flags=re.DOTALL | re.MULTILINE)
    assert workflow
    commands = re.findall(r"run: hollowtrace (.+)", workflow[1])
    assert len(commands) == 2
    for command in commands:
        exit_code, report = cli(tmp_path, *command.split())
        assert (exit_code, report["status"]) == (0, "clean"), command
    pytest_run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_agent.py"]
    done = subprocess.run(
        pytest_run, cwd=tmp_path, capture_output=True, encoding="utf-8", check=False
    )
    assert done.returncode == 0, done.stdout
    assert "2 passed" in done.stdout


# The guides ------------------------------------------------------------------------------------


def test_the_integration_guide_runs(tmp_path: Path) -> None:
    write(tmp_path, INTEGRATION)
    assert cli(tmp_path, "contextloss", "other_provider.py:run")[0] == 0
    exit_code, report = cli(tmp_path, "contextloss", "staged_check.py:run")
    assert exit_code == 1
    [finding] = report["findings"]
    transition = finding["where"]["transition"]
    shown = f"after {transition['last_intact']}, in {transition['first_changed']}"
    assert f"`lost    {shown}`" in INTEGRATION


def test_the_policy_examples_are_valid(tmp_path: Path) -> None:
    blocks = re.findall(r"^```toml\n(.*?)^```", INTEGRATION, flags=re.DOTALL | re.MULTILINE)
    policies = [block for block in blocks if "[contextloss" in block]
    assert len(policies) == 4
    for number, block in enumerate(policies):
        file = tmp_path / f"{number}.toml"
        file.write_text(block, encoding="utf-8")
        policy = load_policy(file)
        assert policy.keys or policy.allow or policy.facts


def test_the_report_example_is_a_real_report(tmp_path: Path) -> None:
    write(tmp_path, README, ("orders[:40]", "orders[:98]"))
    _, report = cli(tmp_path, "contextloss", "check_orders.py:run")
    example = re.search(r"^```json\n(.*?)^```", REPORTS, flags=re.DOTALL | re.MULTILINE)
    assert example
    assert json.loads(example[1]) == report


def test_every_code_is_documented() -> None:
    source = "".join(
        path.read_text(encoding="utf-8") for path in (ROOT / "hollowtrace").rglob("*.py")
    )
    used = set(FINDING_CODES) | set(
        re.findall(r'\b(?:Finding|Problem|Note)\(\s*"([a-z]+(?:-[a-z]+)*)"', source)
    )
    used |= set(re.findall(r'"(invalid-[a-z]+)"', source))
    documented = set()
    for line in REPORTS.splitlines():
        if re.match(r"\| `[a-z]+(-[a-z]+)*`", line):
            documented |= set(re.findall(r"`([a-z-]+)`", line.split("|")[1]))
    documented -= {"findings", "errors", "suppressed", "notes"}
    assert documented == used


# Every page ------------------------------------------------------------------------------------


def anchors(page: Path) -> set[str]:
    headings = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {
        re.sub(r"[^\w\- ]", "", heading.replace("`", "").lower()).strip().replace(" ", "-")
        for heading in headings
    }


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.relative_to(ROOT).as_posix())
def test_links_and_code_blocks(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    prose = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    links = re.findall(r"\]\(([^)\s]+)\)", prose)
    links += re.findall(r'(?:src|srcset|href)="([^"]+)"', prose)
    for link in links:
        if link.startswith(("https://", "mailto:")):
            continue
        place, _, anchor = link.partition("#")
        target = (page.parent / place).resolve() if place else page
        assert target.exists(), link
        assert target.is_relative_to(ROOT), link
        if anchor:
            assert anchor in anchors(target), link
    for block in re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE):
        inside_a_function = re.sub("^", "    ", f"pass\n{block}", flags=re.MULTILINE)
        ast.parse(f"async def snippet():\n{inside_a_function}")


@pytest.mark.parametrize(
    "file",
    [*(ROOT / ".github" / "workflows").glob("*.yml"), *(ROOT / "examples" / "ci").glob("*.yml")],
    ids=lambda file: file.name,
)
def test_workflows_are_valid_yaml(file: Path) -> None:
    """GitHub only says so once the file is needed, which for publishing is a release."""
    jobs = yaml.safe_load(file.read_text(encoding="utf-8"))["jobs"]
    for job in jobs.values():
        assert all(isinstance(step.get("run", ""), str) for step in job["steps"])


def test_nothing_is_left_to_fill_in() -> None:
    for page in PAGES:
        text = page.read_text(encoding="utf-8").casefold()
        for word in ("todo", "tbd", "fixme", "lorem ipsum", "coming soon"):
            assert word not in text, f"{page.name} contains {word}"


def test_an_old_gif_is_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    current = render_docs.GIF.read_bytes()
    monkeypatch.setattr(sys, "argv", ["render_docs.py", "--check"])
    assert render_docs.main() == 0

    old = tmp_path / render_docs.GIF.name
    old.write_bytes(current.replace(render_docs.fingerprint(render_docs.story()), b"0" * 64))
    monkeypatch.setattr(render_docs, "GIF", old)
    assert render_docs.main() == 1
    assert "render_gif.py" in capsys.readouterr().out


def test_the_steps_for_your_own_agent_work(tmp_path: Path) -> None:
    page = (ROOT / "docs" / "your-agent.md").read_text(encoding="utf-8")
    write(tmp_path, page)
    exit_code, report = cli(tmp_path, "contextloss", "check_agent.py:run")
    assert (exit_code, codes(report)) == (1, [("missing-record", 60)])
    write(tmp_path, page, ("rows[:40]", "rows"))
    assert cli(tmp_path, "contextloss", "check_agent.py:run")[0] == 0
    pytest_run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    done = subprocess.run(
        [*pytest_run, "test_my_agent.py"], cwd=tmp_path, capture_output=True, check=False
    )
    assert done.returncode == 0, done.stdout
