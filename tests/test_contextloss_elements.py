"""A list that arrives as one text block per element, as MCP servers send it."""

from __future__ import annotations

import json
import random
import time
from typing import Any

import pytest

from hollowtrace import ContextRecorder, Report
from tests.helpers import codes

ROWS = [{"id": n, "status": "paid"} for n in range(1, 6)]


def as_text(item: Any) -> str:
    """What the MCP Python SDK sends: a string as it is, everything else as JSON."""
    return item if isinstance(item, str) else json.dumps(item)


def check(raw: Any, content: Any) -> Report:
    if isinstance(content, list):
        content = [{"type": "text", "text": text} for text in content]
    recorder = ContextRecorder()
    recorder.tool_result("c1", raw, tool="t")
    call = {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}
    recorder.request(
        {
            "messages": [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": content},
            ]
        }
    )
    return recorder.check()


@pytest.mark.parametrize("joined", [False, True], ids=["blocks", "joined"])
@pytest.mark.parametrize(
    "raw",
    [
        ["a@example.com", "b@example.com", "c@example.com"],
        ["only one"],
        ROWS,
        ROWS[:1],
        [1, 2.5, True, None],
        ["5", 5, "true", True, "null", None],
        [5, "5"],
        ["first\nsecond", "first", "third"],
        ["see [1] for {details}", '{"a": 1}', "[1, 2]"],
        ["same", "same", {"id": 1}],
    ],
)
def test_an_intact_list_is_clean(raw: list[Any], joined: bool) -> None:
    texts = [as_text(item) for item in raw]
    report = check(raw, "\n".join(texts) if joined else texts)
    assert (report.status, codes(report)) == ("clean", [])


@pytest.mark.parametrize("separator", ["\n", "\n\n"])
def test_indented_records_can_be_joined(separator: str) -> None:
    assert check(ROWS, separator.join(json.dumps(row, indent=2) for row in ROWS)).ok


def test_a_heading_before_the_records_is_not_a_loss() -> None:
    assert check(ROWS, "\n".join(["Found 5 orders:", *map(json.dumps, ROWS)])).ok


@pytest.mark.parametrize("joined", [False, True], ids=["blocks", "joined"])
class TestLossesAreStillFound:
    def codes(self, raw: list[Any], texts: list[str], joined: bool) -> list[tuple[str, str, int]]:
        report = check(raw, "\n".join(texts) if joined else texts)
        assert report.exit_code == 1
        return codes(report)

    def test_records(self, joined: bool) -> None:
        texts = [json.dumps(row) for row in ROWS[:3]]
        assert self.codes(ROWS, texts, joined) == [("missing-record", "$[*]", 2)]

    def test_a_record_cut_in_half(self, joined: bool) -> None:
        texts = [*(json.dumps(row) for row in ROWS[:4]), '{"id": 5, "sta']
        assert self.codes(ROWS, texts, joined) == [("missing-record", "$[*]", 1)]

    def test_a_field_of_every_record(self, joined: bool) -> None:
        texts = [json.dumps({"id": row["id"]}) for row in ROWS]
        assert self.codes(ROWS, texts, joined) == [("missing-field", "$[*].status", 5)]

    def test_a_string(self, joined: bool) -> None:
        assert self.codes(["a", "b", "c"], ["a", "b"], joined) == [("missing-record", "$[*]", 1)]

    def test_a_changed_string(self, joined: bool) -> None:
        assert self.codes(["alpha", "beta"], ["alpha", "be"], joined) == [
            ("changed-value", "$[*]", 1)
        ]

    def test_null_elements_that_the_server_left_out(self, joined: bool) -> None:
        # https://github.com/modelcontextprotocol/python-sdk/issues/4224
        assert self.codes(["ana", None, "carla"], ["ana", "carla"], joined)

    def test_a_repeated_string(self, joined: bool) -> None:
        assert self.codes(["a", "a", "b"], ["a", "b"], joined)

    def test_prose(self, joined: bool) -> None:
        texts = ["There are five orders.", "All are paid."]
        assert self.codes(ROWS, texts, joined) == [("replaced-by-text", "$", 1)]


def test_one_element_does_not_stand_for_the_list() -> None:
    assert codes(check(["a", "b"], "a")) == [("missing-record", "$[*]", 1)]
    assert codes(check(["a"], "a and more")) == [("replaced-by-text", "$", 1)]


def test_broken_lines_are_not_read_again_and_again() -> None:
    started = time.perf_counter()
    check(["x"], '["a",\n' * 20_000)
    assert time.perf_counter() - started < 5


def test_a_dropped_element_is_never_clean() -> None:
    chance = random.Random(7)
    pool = ["a", "b c", "5", "true", "x\ny", "{", "[1]", 5, 7.5, True, None, {"id": 1}, {"n": "a"}]
    for _ in range(1_500):
        raw = chance.choices(pool, k=chance.randint(2, 6))
        texts = [as_text(item) for item in raw]
        joined = chance.random() < 0.5
        if not joined:
            assert check(raw, texts).ok, raw
        del texts[chance.randrange(len(texts))]
        assert not check(raw, "\n".join(texts) if joined else texts).ok, (raw, texts)
