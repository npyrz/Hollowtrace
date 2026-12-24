"""Facts that must survive when the history of a conversation gets shorter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import ContextPolicy, ContextRecorder, Fact, Report, github
from hollowtrace.cli import main
from hollowtrace.contextloss import PolicyError, load_policy
from hollowtrace.contextloss.facts import contains, normalize
from hollowtrace.render import render
from hollowtrace.terminal import Terminal

ORDER = Fact("order", "A-1042")
SYSTEM = {"role": "system", "content": "You help the customers of a shop."}


def user(text: Any) -> dict[str, Any]:
    return {"role": "user", "content": text}


def assistant(text: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


LONG = [user("Where is order A-1042?"), assistant("It ships on Friday."), user("Which helmet?")]
KEPT = [user("Summary: asked about A-1042."), user("Any news?")]
LOST = [user("Summary: asked about an order."), user("Any news?")]


def check(*bodies: Any, facts: tuple[Fact, ...] = (ORDER,)) -> Report:
    recorder = ContextRecorder()
    for body in bodies:
        recorder.request(body)
    return recorder.check(ContextPolicy(facts=facts))


def chat(*messages: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"messages": [SYSTEM, *messages], **more}


def outcome(report: Report) -> tuple[str, list[str]]:
    return report.status, [item.code for item in (*report.findings, *report.errors)]


LOSS = ("violation", ["missing-fact"])
UNTESTED = ("incomplete", ["shortening-not-observed"])
UNREADABLE = ("incomplete", ["unreadable-history"])
CLEAN: tuple[str, list[str]] = ("clean", [])


def test_a_summary_with_the_fact_is_clean() -> None:
    report = check(chat(*LONG), chat(*KEPT))
    assert outcome(report) == CLEAN
    assert report.details["facts_checked"] == 1
    text = render(report, Terminal(color=False, unicode=False))
    assert "Every fact stayed when the history got shorter  1 fact" in text
    assert "Every tool result" not in text


def test_a_summary_without_it_is_a_loss() -> None:
    more = [*LOST, assistant("No."), user("Really?")]
    report = check(chat(*LONG), chat(*LOST), chat(*more))
    assert outcome(report) == LOSS
    [finding] = report.findings
    assert finding.where["facts"] == ["order"]
    assert finding.where["requests"] == [2, 3]
    assert finding.where["transition"]["last_intact"] == "request 1"


def test_facts_lost_together_are_one_finding() -> None:
    helmet, news = Fact("helmet", "helmet"), Fact("news", "any news")
    report = check(chat(*LONG), chat(*LOST), facts=(ORDER, helmet))
    assert [(f.count, f.where["facts"]) for f in report.findings] == [(2, ["order", "helmet"])]
    # The third fact came after the summary, so this run says nothing about it.
    assert outcome(check(chat(*LONG), chat(*KEPT), facts=(ORDER, news))) == UNTESTED


def test_a_fact_that_comes_back_later_was_still_lost() -> None:
    again = [*LOST, assistant("Which order?"), user("A-1042!")]
    report = check(chat(*LONG), chat(*LOST), chat(*again))
    assert outcome(report) == LOSS
    assert report.findings[0].where["requests"] == [2]


def test_a_sliding_window_is_a_loss_as_well() -> None:
    assert outcome(check(chat(*LONG), chat(*LONG[1:], assistant("Size S.")))) == LOSS


@pytest.mark.parametrize(
    "later",
    [
        [*LONG, assistant("Size S.")],  # it only grew
        [LONG[0], user("Any news?")],  # the message with the fact was not the one that went
    ],
)
def test_without_a_dropped_carrier_nothing_was_tested(later: list[dict[str, Any]]) -> None:
    assert outcome(check(chat(*LONG), chat(*later))) == UNTESTED


def test_a_fact_that_never_appears_is_incomplete() -> None:
    report = check(chat(*LOST), chat(*LOST))
    assert outcome(report) == ("incomplete", ["fact-not-observed"])


def test_the_system_prompt_can_hold_a_fact() -> None:
    pinned = {"role": "system", "content": "You help. The order is A-1042."}
    long, short = {"messages": [pinned, *LONG]}, {"messages": [pinned, *LOST]}
    assert outcome(check(long, short)) == CLEAN
    assert outcome(check(long, long)) == UNTESTED
    # A summary may also be written there.
    summary = {"role": "system", "content": f"{SYSTEM['content']} Summary: order A-1042."}
    assert outcome(check(chat(*LONG), {"messages": [summary, LOST[1]]})) == CLEAN


def test_a_side_request_is_not_a_loss() -> None:
    title = {"messages": [{"role": "system", "content": "Write a title."}, user("helmets")]}
    subagent = chat(user("Search for helmets."))
    report = check(chat(*LONG), title, subagent, chat(*LONG, assistant("S")), chat(*KEPT))
    assert outcome(report) == CLEAN
    assert [note.where["request"] for note in report.notes] == [2, 3]


def test_a_repeated_short_answer_does_not_hide_a_loss() -> None:
    long = [*LONG, assistant("Size S."), user("ok")]
    assert outcome(check(chat(*long), chat(*LOST), chat(*LOST, user("ok")))) == LOSS


def test_a_conversation_that_cannot_be_recognized_is_incomplete() -> None:
    other = {"messages": [{"role": "system", "content": "Something else."}, *LOST]}
    assert outcome(check(chat(*LONG), other)) == UNTESTED
    # The same tools are enough, for example if the prompt has the time in it.
    tools = [{"type": "function", "function": {"name": "find", "parameters": {}}}]
    assert outcome(check(chat(*LONG, tools=tools), {**other, "tools": tools})) == LOSS


def test_each_trace_is_a_conversation() -> None:
    recorder = ContextRecorder()
    for trace, bodies in {"a": (LONG, KEPT), "b": (LOST, LOST), "c": (LONG, LOST)}.items():
        with recorder.trace(trace):
            for body in bodies:
                recorder.request(chat(*body))
    report = recorder.check(ContextPolicy(facts=[ORDER]))
    assert [f.where["trace_id"] for f in report.findings] == ["c"]
    assert not report.errors


# Providers -------------------------------------------------------------------------------------


def gemini(*messages: dict[str, Any]) -> dict[str, Any]:
    turns = [{"role": m["role"], "parts": [{"text": m["content"]}]} for m in messages]
    return {"systemInstruction": {"parts": [{"text": "You help."}]}, "contents": turns}


def bedrock(*messages: dict[str, Any]) -> dict[str, Any]:
    turns = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages]
    return {"system": [{"text": "You help."}], "messages": turns}


def anthropic(*messages: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"system": "You help.", "messages": [*messages], **more}


def responses(*items: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"instructions": "You help.", "input": [*items], **more}


@pytest.mark.parametrize("build", [chat, gemini, bedrock, anthropic, responses])
def test_every_format_is_read(build: Any) -> None:
    assert outcome(check(build(*LONG), build(*KEPT))) == CLEAN
    assert outcome(check(build(*LONG), build(*LOST))) == LOSS


def test_a_compaction_block_replaces_what_comes_before_it() -> None:
    def later(summary: str | None) -> dict[str, Any]:
        block = {"type": "compaction", "content": summary, "encrypted_content": "x"}
        return anthropic(*LONG, assistant([block, {"type": "text", "text": "S"}]), LOST[1])

    assert outcome(check(anthropic(*LONG), later("Order A-1042."))) == CLEAN
    assert outcome(check(anthropic(*LONG), later("An order."))) == LOSS
    assert outcome(check(anthropic(*LONG), later(None))) == UNTESTED  # it failed


def test_an_encrypted_summary_cannot_be_judged() -> None:
    item = {"type": "compaction", "encrypted_content": "gAAAA"}
    assert outcome(check(responses(*LONG), responses(item, LOST[1]))) == UNREADABLE
    assert outcome(check(responses(*LONG), responses(*LONG, item, LOST[1]))) == UNREADABLE
    assert outcome(check(responses(*LONG), responses(item, KEPT[0]))) == CLEAN
    trigger = {"type": "compaction_trigger"}
    assert outcome(check(responses(*LONG), responses(*LONG, trigger))) == UNTESTED


def test_tool_results_that_the_provider_may_clear() -> None:
    call = {"type": "tool_use", "id": "t1", "name": "find", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": '{"order": "A-1042"}'}
    history = [user("Where is it?"), assistant([call]), user([result])]
    clearing = {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}}
    policy = ContextPolicy(facts=[ORDER], ignore_uncaptured=True)
    for more, codes in ((clearing, ["unreadable-history"]), ({}, ["shortening-not-observed"])):
        recorder = ContextRecorder()
        recorder.request(anthropic(*history))
        recorder.request(anthropic(*history, assistant("Friday."), user("Thanks"), **more))
        assert [e.code for e in recorder.check(policy).errors] == codes


def test_history_on_the_server_cannot_be_followed() -> None:
    more = responses(user("Any news?"), previous_response_id="r1")
    assert outcome(check(responses(*LONG), more)) == UNTESTED
    # What was sent there still counts once a complete request follows.
    news = responses(user("It is A-1042."), previous_response_id="r1")
    assert outcome(check(responses(LONG[2]), news, responses(LONG[2], *LOST))) == LOSS


def test_new_messages_do_not_change_an_earlier_request() -> None:
    twin = Fact("twin", ORDER.text)
    later = responses(user("It is A-1042."), previous_response_id="r1")
    report = check(responses(*LONG), responses(*LOST), later, facts=(ORDER, twin))
    assert outcome(report) == LOSS
    assert report.findings[0].where["facts"] == ["order", "twin"]


def test_new_messages_join_the_conversation_with_the_same_instructions() -> None:
    guard = {"instructions": "Is this allowed?", "input": [user("Which helmet?")]}
    news = responses(user("It is A-1042."), previous_response_id="r1")
    report = check(responses(LONG[2]), guard, news, guard, responses(LONG[2], *KEPT))
    assert outcome(report) == CLEAN


def test_thoughts_and_tool_descriptions_do_not_count() -> None:
    thought = assistant([{"type": "thinking", "thinking": "A-1042", "signature": "A-1042"}])
    tools = [{"name": "find", "description": "Such as A-1042"}]
    long, short = anthropic(*LONG, tools=tools), anthropic(thought, *LOST, tools=tools)
    assert outcome(check(long, short)) == LOSS


# The text --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "wanted", "found"),
    [
        ("Order **a-1042**.", "A-1042", True),
        ("order A\u20111042", "A-1042", True),
        ("never\n   email", "Never email", True),
        ("don\u2019t email", "don't email", True),
        ("BA-1042", "A-1042", False),
        ("A-10421", "A-1042", False),
        ("costs 50.", "50", True),
        ("costs 50, or 60", "50", True),
        ("costs 50.5", "50", False),
        ("costs 1,050", "50", False),
        ("150 or 50", "50", True),
        ("\u8ba2\u5355A-1042\u53f7", "A-1042", True),
        ("order_50", "50", False),
        ("(50%)", "50%", True),
        ("A-1042,1850", "A-1042", True),
        ("due 2027-01-15T09:00", "2027-01-15", True),
        ("due 2027-01-15th", "2027-01-15", False),
    ],
)
def test_whole_words_count(text: str, wanted: str, found: bool) -> None:
    assert contains(normalize(text), normalize(wanted)) is found


def test_any_wording_will_do() -> None:
    fact = Fact("no email", ["never email", "phone only"])
    long, short = chat(user("Never email me."), LONG[1]), chat(user("Contact: phone only."))
    assert outcome(check(long, short, facts=(fact,))) == CLEAN


def test_json_is_read_as_data() -> None:
    city = Fact("city", "K\u00f6ln")
    number = Fact("number", "1042")
    data = json.dumps({"city": "K\u00f6ln", "ids": [1041, 1042]})
    assert "K\u00f6ln" not in data
    report = check(chat(user(data)), chat(user(f"{data} ")), facts=(city, number))
    assert outcome(report)[1] == ["shortening-not-observed"] * 2
    # Two values next to each other are not one text.
    pair = Fact("pair", "never email")
    apart = chat(user([{"type": "text", "text": "never"}, {"type": "text", "text": "email"}]))
    assert outcome(check(apart, facts=(pair,)))[1] == ["fact-not-observed"]


# Around it -------------------------------------------------------------------------------------


def test_reports_show_the_name_and_never_the_text() -> None:
    fact = Fact("parcel", "SECRET-7")
    reports = [
        check(chat(user("SECRET-7"), LONG[1]), chat(*LOST), facts=(fact,)),
        check(chat(user("SECRET-7")), facts=(fact,)),
        check(chat(*LONG), facts=(fact,)),
    ]
    for report in reports:
        shown = render(report, Terminal(color=False, unicode=False), show_keys=True)
        assert "parcel" in shown
        assert "SECRET" not in shown + report.to_json(show_keys=True) + repr(fact)
        # The page of a public run quotes nothing from a policy.
        assert "parcel" not in github.summary(report) + (github.annotation(report) or "")


def test_tool_results_are_checked_as_before() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", {"order": "A-1042", "total": 5}, tool="find")
    call = {"id": "c1", "type": "function", "function": {"name": "find", "arguments": "{}"}}
    output = {"role": "tool", "tool_call_id": "c1", "content": '{"order": "A-1042"}'}
    recorder.request(chat(LONG[0], {"role": "assistant", "tool_calls": [call]}, output))
    recorder.request(chat(*LOST))
    report = recorder.check(ContextPolicy(facts=[ORDER]))
    assert [f.code for f in report.findings] == ["missing-field", "missing-fact"]


def test_the_command_line_and_the_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    recorder = ContextRecorder()
    for body in (LONG, [user("Summary: number 1042."), user("Any news?")]):
        recorder.request(chat(*body))
    trace = str(recorder.save(tmp_path / "t.jsonl", include_raw_values=True))
    config = tmp_path / "p.toml"
    config.write_text('[[contextloss.fact]]\nname = "order"\ntext = ["A-1042", "x=y"]\n')
    given = ["contextloss", trace, "--config", str(config)]
    assert main(given) == 1
    assert "facts   order" in capsys.readouterr().out
    # The command line replaces the fact of the same name, and may give several wordings.
    assert main([*given, "--fact", "order=A-1042", "--fact", "order=number 1042"]) == 0
    assert main(["contextloss", trace, "--fact", "A-1042"]) == 2
    assert main(["claude", "How many?", "--mcp", "shop", "--config", str(config)]) == 2
    assert "this command asks one question" in capsys.readouterr().out


@pytest.mark.parametrize(
    "table",
    [
        "fact = 1",
        "[[contextloss.fact]]\nname = 'a'",
        "[[contextloss.fact]]\nname = ' '\ntext = 'a'",
        "[[contextloss.fact]]\nname = 'a'\ntext = ' ** '",
        "[[contextloss.fact]]\nname = 'a'\ntext = []",
        "[[contextloss.fact]]\nname = 'a'\ntext = 5",
        "[[contextloss.fact]]\nname = 'a'\ntext = 'b'\nreason = 'c'",
        "[[contextloss.fact]]\nname = 'a'\ntext = 'b'\n" * 2,
    ],
)
def test_an_unusable_fact_is_refused(tmp_path: Path, table: str) -> None:
    file = tmp_path / "p.toml"
    file.write_text(f"[contextloss]\n{table}\n", encoding="utf-8")
    with pytest.raises(PolicyError):
        load_policy(file)
