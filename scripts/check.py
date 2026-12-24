"""Run every release check with one command.

Setup, in a virtual environment: python -m pip install -e ".[dev]"

  python scripts/check.py         everything that works offline
  python scripts/check.py --full  the same, then the seven public validation cases
                                  (run python validation/prepare.py once before)
  python scripts/check.py --stores  only the examples with Chroma, Mem0 and pgvector
                                  (needs the "stores" extra and Postgres in TEST_POSTGRES_URL)

Exit codes: 0 every check ran and passed, 1 a check failed, 2 a check could not run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import release
from release import ROOT, CannotRun, StepFailed


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[], None]


def python(*arguments: str) -> Callable[[], None]:
    """A step that runs a command with this interpreter and requires exit code 0."""

    def run() -> None:
        code = subprocess.run([sys.executable, *arguments], cwd=ROOT, check=False).returncode
        if code != 0:
            raise StepFailed(f"exit code {code}")

    return run


def validation() -> None:
    """The seven public cases. Exit code 2 means that at least one could not run."""
    command = [sys.executable, "validation/run.py"]
    code = subprocess.run(command, cwd=ROOT, check=False).returncode
    if code == 2:
        raise CannotRun("a validation case is incomplete")
    if code != 0:
        raise StepFailed("a validation case did not match its expectations")


STEPS = (
    Step("format", python("-m", "ruff", "format", "--check", ".")),
    Step("lint", python("-m", "ruff", "check", ".")),
    Step("types", python("-m", "mypy")),
    Step("tests", python("-m", "pytest", "-q")),
    Step("generated docs", python("scripts/render_docs.py", "--check")),
    Step("fresh checkout", release.fresh_checkout),
    Step("package contents", release.package_contents),
    Step("installed package", release.installed_package),
    Step("example regressions", release.example_regressions),
)
FULL = (*STEPS, Step("public validation", validation))
STORES = (Step("store examples", release.store_examples),)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--full", action="store_true", help="also run the public validation cases")
    choice.add_argument("--stores", action="store_true", help="run only the store examples")
    options = parser.parse_args()
    steps = FULL if options.full else STORES if options.stores else STEPS

    # Every check starts out as not run. Only its own success can change that to passed.
    outcomes = dict.fromkeys((step.name for step in steps), "incomplete")
    for step in steps:
        print(f"\n== {step.name}", flush=True)
        started = time.perf_counter()
        try:
            step.run()
        except StepFailed as error:
            outcomes[step.name] = "failed"
            print(f"-- failed: {error}", flush=True)
        except (CannotRun, OSError) as error:
            print(f"-- incomplete: {error}", flush=True)
        else:
            outcomes[step.name] = "passed"
            print(f"-- passed in {time.perf_counter() - started:.1f}s", flush=True)

    print("\n== summary")
    for name, outcome in outcomes.items():
        print(f"{outcome:<10} {name}")
    passed = list(outcomes.values()).count("passed")
    print(f"\n{passed} of {len(steps)} checks passed", flush=True)
    if "failed" in outcomes.values():
        return 1
    return 0 if passed == len(steps) else 2


if __name__ == "__main__":
    raise SystemExit(main())
