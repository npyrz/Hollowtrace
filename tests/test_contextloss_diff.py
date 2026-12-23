"""What counts as a difference, and where it is reported."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from typing import Any, ClassVar

import pytest

from hollowtrace import Allow, ContextPolicy
from tests.helpers import codes, compare_once


@pytest.mark.parametrize(
    ("raw", "sent", "expected"),
    [
        ({"a": None}, {}, ("missing-field", "$.a", 1)),
        ({"a": None}, {"a": False}, ("changed-type", "$.a", 1)),
        ({"a": None}, {"a": 0}, ("changed-type", "$.a", 1)),
        ({"a": None}, {"a": ""}, ("changed-type", "$.a", 1)),
        ({"a": False}, {"a": 0}, ("changed-type", "$.a", 1)),
        ({"a": True}, {"a": 1}, ("changed-type", "$.a", 1)),
        ({"a": 0}, {"a": ""}, ("changed-type", "$.a", 1)),
        ({"a": 0}, {"a": 1}, ("changed-value", "$.a", 1)),
        ({"a": "x"}, {"a": ""}, ("changed-value", "$.a", 1)),
        ({"a": 7}, {"a": "7"}, ("changed-type", "$.a", 1)),
        ({"a": []}, {"a": {}}, ("changed-type", "$.a", 1)),
        ({"a": [1]}, {"a": []}, ("missing-record", "$.a[*]", 1)),
        ({}, {"a": 1}, ("unexpected-field", "$.a", 1)),
        ({"a": []}, {"a": [1]}, ("unexpected-record", "$.a[*]", 1)),
        ({"a": {"b": {"c": 1}}}, {"a": {"b": {"c": 2}}}, ("changed-value", "$.a.b.c", 1)),
        ({"a": {"b": 1, "c": 2}}, {}, ("missing-field", "$.a", 1)),
        ([1, 2], [1], ("missing-record", "$[*]", 1)),
    ],
)
def test_each_kind_of_difference(raw: Any, sent: Any, expected: tuple[str, str, int]) -> None:
    report = compare_once(raw, sent)
    assert report.exit_code == 1
    assert codes(report) == [expected]


@pytest.mark.parametrize(
    ("raw", "sent"),
    [
        ({"a": 1}, {"a": 1.0}),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ({"a": 2**70}, {"a": 2**70}),
        ([], []),
        ("plain text", "plain text"),
        ("plain text", '"plain text"'),
        (None, "null"),
        (True, "true"),
        (5, "5"),
        ('{"a": 1}', '{"a":1}'),
        ({"name": "Zoë ☕"}, json.dumps({"name": "Zoë ☕"}, ensure_ascii=False)),
    ],
)
def test_equal_values_pass(raw: Any, sent: Any) -> None:
    assert compare_once(raw, sent).status == "clean"


def test_changed_type_names_both_types() -> None:
    [finding] = compare_once({"total": 12.5}, {"total": "12.5"}).findings
    assert finding.message == "A value changed type from number to string"


def test_dropping_an_interior_record_reports_only_that_record() -> None:
    rows = [{"id": n, "status": "open"} for n in range(5)]
    report = compare_once(rows, rows[:2] + rows[3:])
    [finding] = report.findings
    assert codes(report) == [("missing-record", "$[*]", 1)]
    assert [(i.path, i.key) for i in finding.instances] == [("$[2]", {"id": 2})]


def test_a_missing_record_counts_once_however_nested() -> None:
    wide = {"id": 1, "customer": {"name": "a", "tags": [1, 2, 3]}, "lines": [{"sku": "x"}]}
    assert codes(compare_once([wide, {"id": 2}], [{"id": 2}])) == [("missing-record", "$[*]", 1)]


def test_one_field_missing_from_every_record_is_one_finding() -> None:
    rows = [{"id": n, "status": "open"} for n in range(10)]
    report = compare_once({"rows": rows}, {"rows": [{"id": r["id"]} for r in rows]})
    assert codes(report) == [("missing-field", "$.rows[*].status", 10)]
    assert report.findings[0].instances[3].path == "$.rows[3].status"


def test_nested_change_inside_a_reordered_list_is_attributed_to_the_right_record() -> None:
    rows = [{"id": n, "price": {"amount": n * 10}} for n in range(4)]
    sent = deepcopy(rows)[::-1]
    sent[0]["price"]["amount"] = 0  # record 3
    [finding] = compare_once(rows, sent).findings
    assert (finding.code, finding.instances[0].path) == ("changed-value", "$[3].price.amount")
    assert finding.instances[0].key == {"id": 3}


class TestRecordKeys:
    def test_configured_key_beats_the_detected_one(self) -> None:
        raw = [{"id": n, "row": 10 + n, "v": n} for n in range(3)]
        sent = [{"row": r["row"], "v": r["v"]} for r in raw[::-1]]
        report = compare_once(raw, sent, ContextPolicy(keys={"$": "row"}))
        assert codes(report) == [("missing-field", "$[*].id", 3)]

    def test_composite_key(self) -> None:
        raw = [{"order": o, "line": n, "qty": 1} for o in (1, 2) for n in (1, 2)]
        policy = ContextPolicy(keys={"lines": ["order", "line"]})
        report = compare_once({"lines": raw}, {"lines": raw[::-1][1:]}, policy)
        assert report.findings[0].instances[0].key == {"order": 2, "line": 2}

    def test_owner_name_picks_between_two_unique_ids(self) -> None:
        raw = [{"customer_id": 100 - n, "order_id": n} for n in range(3)]
        [finding] = compare_once({"orders": raw}, {"orders": raw[1:]}).findings
        assert finding.instances[0].key == {"order_id": 0}

    def test_losing_one_exact_duplicate_is_counted(self) -> None:
        raw = [{"id": 1, "v": "a"}, {"id": 1, "v": "a"}, {"id": 2, "v": "b"}]
        report = compare_once(raw, raw[1:], ContextPolicy(keys={"$": "id"}))
        assert codes(report) == [("missing-record", "$[*]", 1)]
        assert "duplicate-keys" in [n.code for n in report.notes]

    def test_duplicates_that_changed_are_ambiguous_not_guessed(self) -> None:
        raw = [{"id": 1, "v": "a"}, {"id": 1, "v": "b"}]
        sent = [{"id": 1, "v": "c"}, {"id": 1, "v": "d"}]
        report = compare_once(raw, sent, ContextPolicy(keys={"$": "id"}))
        assert report.exit_code == 2
        assert [e.code for e in report.errors] == ["ambiguous-records"]

    def test_certain_loss_is_kept_next_to_the_ambiguity(self) -> None:
        raw = [{"name": n, "v": n} for n in "abc"]
        sent = [{"name": "x", "v": "x"}]
        report = compare_once(raw, sent)
        assert report.exit_code == 2
        assert codes(report) == [("missing-record", "$[*]", 2)]
        assert [i.path for i in report.findings[0].instances] == ["$[?]", "$[?]"]

    def test_records_that_lost_their_key_are_paired_by_what_survived(self) -> None:
        raw = [{"id": n, "name": f"n{n}"} for n in range(5)]
        sent = [r if r["id"] != 3 else {"name": "n3"} for r in raw]
        report = compare_once(raw, sent, ContextPolicy(keys={"$": "id"}))
        assert codes(report) == [("missing-field", "$[*].id", 1)]
        assert report.findings[0].instances[0].path == "$[3].id"

    def test_all_records_lost_their_id(self) -> None:
        raw = [{"id": n, "name": f"n{n}"} for n in range(5)]
        report = compare_once(raw, [{"name": r["name"]} for r in raw])
        assert codes(report) == [("missing-field", "$[*].id", 5)]
        assert [n.code for n in report.notes] == ["paired-by-position"]

    def test_scalar_lists_report_what_was_swapped_out(self) -> None:
        report = compare_once({"tags": ["a", "b", "c"]}, {"tags": ["a", "x"]})
        assert codes(report) == [
            ("missing-record", "$.tags[*]", 2),
            ("unexpected-record", "$.tags[*]", 1),
        ]


class TestSerializedOutput:
    rows: ClassVar = [{"id": n, "note": "x" * 20} for n in range(10)]

    def test_sliced_json_reports_the_cut_and_every_record_behind_it(self) -> None:
        text = json.dumps(self.rows)
        report = compare_once(self.rows, text[: len(text) // 2])
        assert codes(report) == [("broken-json", "$", 1), ("missing-record", "$[*]", 5)]
        assert f"at character {len(text) // 2} of {len(text) // 2}" in report.findings[0].message
        assert [i.key for i in report.findings[1].instances] == [{"id": n} for n in range(5, 10)]

    @pytest.mark.parametrize("suffix", ["...", "\n[Response truncated]", "…"])
    def test_a_truncation_marker_does_not_hide_the_cut(self, suffix: str) -> None:
        text = json.dumps({"id": 1, "body": "y" * 50, "reviewer": "someone"})
        report = compare_once(json.loads(text), text[:40] + suffix)
        assert codes(report) == [
            ("broken-json", "$", 1),
            ("missing-field", "$.body", 1),
            ("missing-field", "$.reviewer", 1),
        ]

    def test_a_cut_number_is_not_reported_as_a_changed_value(self) -> None:
        report = compare_once({"a": 1, "b": 1234}, '{"a": 1, "b": 12')
        assert codes(report) == [("broken-json", "$", 1), ("missing-field", "$.b", 1)]

    def test_python_repr_is_compared_and_noted(self) -> None:
        raw = {"ok": True, "none": None, "rows": [1, 2]}
        report = compare_once(raw, str(raw))
        assert report.status == "clean"
        assert [n.code for n in report.notes] == ["python-repr"]
        assert codes(compare_once(raw, str({"ok": True, "none": None, "rows": [1]}))) == [
            ("missing-record", "$.rows[*]", 1)
        ]

    def test_json_inside_other_text_is_compared(self) -> None:
        raw = {"rows": [1, 2]}
        report = compare_once(raw, f"Tool said:\n```json\n{json.dumps(raw)}\n```")
        assert (report.status, [n.code for n in report.notes]) == ("clean", ["wrapped-json"])

    @pytest.mark.parametrize("text", ["100 orders, one needs review", "[cleared]", "{hidden}", ""])
    def test_prose_is_reported_as_replacement(self, text: str) -> None:
        assert codes(compare_once({"rows": [1]}, text)) == [("replaced-by-text", "$", 1)]

    def test_cut_plain_text(self) -> None:
        [finding] = compare_once("word " * 100, "word " * 40).findings
        assert finding.code == "cut-off-text"
        assert finding.message == "The text result was cut from 500 characters to 200 characters"


class TestAllowRules:
    raw: ClassVar = {"orders": [{"id": n, "email": "a@example.com", "note": "n"} for n in range(3)]}

    def test_an_allowed_omission_is_shown_and_an_unexpected_one_still_fails(self) -> None:
        sent = {"orders": [{"id": n} for n in range(3)]}
        policy = ContextPolicy(allow=[Allow("orders[*].email", reason="never sent to the model")])
        report = compare_once(self.raw, sent, policy)
        assert codes(report) == [("missing-field", "$.orders[*].note", 3)]
        [allowed] = report.suppressed
        assert (allowed.reason, allowed.finding.count) == ("never sent to the model", 3)

    def test_redaction_must_match_the_exact_replacement(self) -> None:
        rule = Allow(
            "orders[*].email", code="changed-value", replacement="[REDACTED]", reason="privacy"
        )
        sent = deepcopy(self.raw)
        for order in sent["orders"]:
            order["email"] = "[REDACTED]"
        assert compare_once(self.raw, sent, ContextPolicy(allow=[rule])).status == "clean"
        sent["orders"][1]["email"] = "b@example.com"
        report = compare_once(self.raw, sent, ContextPolicy(allow=[rule]))
        assert codes(report) == [("changed-value", "$.orders[*].email", 1)]

    def test_one_named_record_may_go_missing_but_not_another(self) -> None:
        rule = Allow("orders[id=1]", code="missing-record", reason="test order")
        policy = ContextPolicy(allow=[rule])
        assert compare_once(self.raw, {"orders": self.raw["orders"][::2]}, policy).ok
        assert codes(compare_once(self.raw, {"orders": self.raw["orders"][:1]}, policy)) == [
            ("missing-record", "$.orders[*]", 1)
        ]

    def test_a_limit_stops_covering_after_that_many(self) -> None:
        rule = Allow("orders[*]", code="missing-record", reason="page size", limit=1)
        report = compare_once(self.raw, {"orders": []}, ContextPolicy(allow=[rule]))
        assert codes(report) == [("missing-record", "$.orders[*]", 2)]
        assert report.suppressed[0].finding.count == 1

    def test_a_rule_for_one_tool_leaves_others_alone(self) -> None:
        rule = Allow("a", tool="other_tool", reason="only there")
        report = compare_once({"a": 1}, {}, ContextPolicy(allow=[rule]))
        assert codes(report) == [("missing-field", "$.a", 1)]
        assert [n.code for n in report.notes] == ["unused-rule"]


def _random_value(rng: random.Random, depth: int) -> Any:
    kinds = ["null", "bool", "int", "float", "str"] + (["list", "dict", "records"] if depth else [])
    match rng.choice(kinds):
        case "null":
            return None
        case "bool":
            return rng.random() < 0.5
        case "int":
            return rng.randint(-5, 5)
        case "float":
            return rng.choice([0.5, 1.25, -3.75])
        case "str":
            return rng.choice(["", "a", "b", "0", "null", "é"])
        case "list":
            return [_random_value(rng, 0) for _ in range(rng.randint(0, 4))]
        case "dict":
            return {f"f{n}": _random_value(rng, depth - 1) for n in range(rng.randint(0, 4))}
        case _:
            return [
                {"id": n, "value": _random_value(rng, depth - 1)} for n in range(rng.randint(2, 5))
            ]


def _shuffle_records(rng: random.Random, value: Any) -> Any:
    if isinstance(value, dict):
        items = [(name, _shuffle_records(rng, item)) for name, item in value.items()]
        rng.shuffle(items)
        return dict(items)
    if isinstance(value, list):
        items = [_shuffle_records(rng, item) for item in value]
        rng.shuffle(items)
        return items
    return value


def _record_lists(value: Any) -> list[list[dict[str, Any]]]:
    found = []
    if isinstance(value, dict):
        for item in value.values():
            found += _record_lists(item)
    elif isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            found.append(value)
        for item in value:
            found += _record_lists(item)
    return found


@pytest.mark.parametrize("seed", range(150))
def test_random_values_survive_reordering_and_notice_one_removed_record(seed: int) -> None:
    """On failure, rerun with the seed shown in the test ID to get the same value."""
    rng = random.Random(seed)
    raw = {"root": _random_value(rng, 3), "rows": [{"id": n, "v": n} for n in range(4)]}
    sent = _shuffle_records(rng, deepcopy(raw))
    assert compare_once(raw, sent).status == "clean"

    victim = rng.choice([rows for rows in _record_lists(sent) if rows])
    victim.pop(rng.randrange(len(victim)))
    report = compare_once(raw, sent)
    assert report.exit_code == 1
    assert [(f.code, f.count) for f in report.findings] == [("missing-record", 1)]


@pytest.mark.parametrize("seed", range(100))
def test_random_cuts_never_crash_or_pass(seed: int) -> None:
    rng = random.Random(1000 + seed)
    raw = {"root": _random_value(rng, 3), "rows": [{"id": n, "v": "x" * n} for n in range(4)]}
    text = json.dumps(raw)
    report = compare_once(raw, text[: rng.randrange(1, len(text))])
    assert report.exit_code == 1
    assert report.findings[0].code == "broken-json"
