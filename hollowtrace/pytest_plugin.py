"""The ``context_recorder`` fixture. pytest loads this file through an entry point.

It is the only module that imports pytest, and nothing else in the package imports it. Since it
loads in every test run of everyone who installed Hollowtrace, it sticks to what old versions of
pytest have as well.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from weakref import WeakKeyDictionary

import pytest

from hollowtrace import github
from hollowtrace.contextloss import ContextPolicy, ContextRecorder, PolicyError, load_policy
from hollowtrace.render import render
from hollowtrace.terminal import Terminal

MARKER = "context_policy"
SETTING = "hollowtrace_config"
SUMMARY = "--hollowtrace-github-summary"

_recordings: WeakKeyDictionary[pytest.Item, tuple[ContextRecorder, ContextPolicy]] = (
    WeakKeyDictionary()
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        SETTING, "TOML file with the default [contextloss] policy for the context_recorder fixture"
    )
    parser.getgroup("hollowtrace").addoption(
        SUMMARY,
        action="store_true",
        help="in GitHub Actions, show failed context_recorder checks on the page of the run, "
        "without any values",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{MARKER}(policy=None, /, **settings): what this test may drop. Takes a ContextPolicy, "
        "the path of a TOML file, or the settings of a ContextPolicy.",
    )


@pytest.fixture
def context_recorder(request: pytest.FixtureRequest) -> ContextRecorder:
    """A ContextRecorder that is checked when the test ends.

    The test fails if a tool result did not reach the model request intact, or if the check
    could not finish. A test that already failed keeps its own error.
    """
    recorder = ContextRecorder()
    try:
        policy = _policy(request.node)
    except PolicyError as error:
        pytest.fail(f"The policy for context_recorder cannot be used: {error}", pytrace=False)
    _recordings[request.node] = (recorder, policy)
    return recorder


@pytest.hookimpl(trylast=True)
def pytest_runtest_call(item: pytest.Item) -> None:
    """Check after the test body, as part of the test.

    pytest runs the body in the same hook, and does not get here if it raised. In a fixture's
    teardown, the same failure would count as an error next to a passed test.
    """
    if (recording := _recordings.pop(item, None)) is None:
        return
    recorder, policy = recording
    report = recorder.check(policy, target=item.nodeid)
    if not report.ok:
        if item.config.getoption(SUMMARY):
            with contextlib.suppress(OSError):  # the test fails either way
                github.write_summary(report)
        pytest.fail(render(report, Terminal()), pytrace=False)


def _policy(item: pytest.Item) -> ContextPolicy:
    """The closest marker decides. Without one, the project's setting does."""
    marker = item.get_closest_marker(MARKER)
    if marker is None:
        default = item.config.getini(SETTING)
        return load_policy(item.config.rootpath / default) if default else ContextPolicy()
    if len(marker.args) + bool(marker.kwargs) != 1:
        raise PolicyError(f"give {MARKER} either one policy, one file or settings")
    if marker.kwargs:
        try:
            return ContextPolicy(**marker.kwargs)
        except TypeError as error:
            raise PolicyError(str(error)) from None
    [given] = marker.args
    if isinstance(given, ContextPolicy):
        return given
    if isinstance(given, str | Path):
        return load_policy(item.config.rootpath / given)
    raise PolicyError(f"{MARKER} takes a ContextPolicy or a path, not {type(given).__name__}")
