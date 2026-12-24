"""The context_recorder fixture, tried out in small pytest runs of its own."""

from __future__ import annotations

import pytest

CHECKS = """
import json

import pytest

from hollowtrace import Allow, ContextPolicy

ORDERS = [{"order_id": n, "note": "secret-value"} for n in range(5)]


def agent(recorder, sent):
    recorder.tool_result("c1", ORDERS, tool="list_orders")
    call = {"id": "c1", "type": "function", "function": {"name": "list_orders"}}
    recorder.request({"messages": [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps(sent)},
    ]})


NO_NOTES = [{"order_id": o["order_id"]} for o in ORDERS]
"""

TOML = """
[[contextloss.allow]]
path = "[*].note"
reason = "internal"
"""


def run(pytester: pytest.Pytester, tests: str, **outcomes: int) -> str:
    pytester.makepyfile(CHECKS + tests)
    result = pytester.runpytest_inprocess("-p", "no:cacheprovider")
    result.assert_outcomes(**outcomes)
    return result.stdout.str()


def test_an_intact_result_passes_and_a_loss_fails_the_test_itself(
    pytester: pytest.Pytester,
) -> None:
    output = run(
        pytester,
        """
def test_intact(context_recorder):
    agent(context_recorder, ORDERS)

def test_loss(context_recorder):
    agent(context_recorder, ORDERS[:2])
""",
        passed=1,
        failed=1,  # and no errors: the loss belongs to the test, not to a teardown
    )
    assert "3 of 5 records never reached the model request" in output
    assert "test_loss" in output
    assert "secret-value" not in output


def test_a_check_that_could_not_finish_fails_too(pytester: pytest.Pytester) -> None:
    output = run(
        pytester,
        """
def test_nothing_recorded(context_recorder):
    pass

def test_never_sent(context_recorder):
    context_recorder.tool_result("c1", ORDERS, tool="list_orders")
""",
        failed=2,
    )
    assert "nothing-compared" in output
    assert "not-delivered" in output


def test_a_test_that_fails_or_skips_keeps_its_own_outcome(pytester: pytest.Pytester) -> None:
    output = run(
        pytester,
        """
def test_wrong_answer(context_recorder):
    agent(context_recorder, ORDERS[:2])
    assert "the agent" == "was wrong"

def test_skipped(context_recorder):
    pytest.skip("not here")

@pytest.mark.xfail(strict=True)
def test_known_loss(context_recorder):
    agent(context_recorder, ORDERS[:2])

def test_without_the_fixture():
    pass
""",
        failed=1,
        skipped=1,
        xfailed=1,
        passed=1,
    )
    assert "was wrong" in output
    assert "never reached" not in output


def test_the_policy_can_be_set_per_test(pytester: pytest.Pytester) -> None:
    pytester.makefile(".toml", notes=TOML)
    run(
        pytester,
        """
RULE = Allow("[*].note", reason="internal")

@pytest.mark.context_policy(ContextPolicy(allow=[RULE]))
def test_object(context_recorder):
    agent(context_recorder, NO_NOTES)

@pytest.mark.context_policy(allow=[RULE])
def test_settings(context_recorder):
    agent(context_recorder, NO_NOTES)

@pytest.mark.context_policy("notes.toml")
def test_file(context_recorder):
    agent(context_recorder, NO_NOTES)

def test_default(context_recorder):
    agent(context_recorder, NO_NOTES)
""",
        passed=3,
        failed=1,
    )


def test_a_project_can_set_a_default_that_a_marker_replaces(pytester: pytest.Pytester) -> None:
    pytester.makefile(".toml", notes=TOML)
    pytester.makeini("[pytest]\nhollowtrace_config = notes.toml\naddopts = --strict-markers")
    run(
        pytester,
        """
def test_default(context_recorder):
    agent(context_recorder, NO_NOTES)

@pytest.mark.context_policy(ContextPolicy())
def test_strict(context_recorder):
    agent(context_recorder, NO_NOTES)
""",
        passed=1,
        failed=1,
    )


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ("'missing.toml'", "cannot read missing.toml"),
        ("history='sometimes'", "history must be one of"),
        ("colour='red'", "colour"),
        ("5", "not int"),
        ("", "either one policy"),
    ],
)
def test_an_unusable_policy_stops_the_test_before_it_runs(
    pytester: pytest.Pytester, arguments: str, said: str
) -> None:
    output = run(
        pytester,
        f"""
@pytest.mark.context_policy({arguments})
def test_never_runs(context_recorder):
    raise SystemExit("ran anyway")
""",
        errors=1,
    )
    assert said in output
    assert "ran anyway" not in output.split("ERROR at setup")[0]
