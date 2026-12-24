"""Did the facts that must stay survive when the history of a conversation got shorter?

A fact is a text that you name, such as an order number. From the first request that has it, every
later request of the same conversation must have it. That is only a test if the message that carried
the fact went away, because of a summary or a limit. Texts are compared, never their meaning.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from hollowtrace.contextloss.decode import parse_container
from hollowtrace.contextloss.diff import canonical

_DATE = re.compile(r"\d{4}-\d\d-\d\d")
_SEPARATOR = "\0"  # a fact cannot begin in one value and end in the next
_SYSTEM = ("system", "developer")
_SYSTEM_FIELDS = ("system", "instructions", "systemInstruction", "system_instruction")
# Never read by the model as text, or, like its earlier thoughts, often left out by the provider.
_THOUGHTS = ("thinking", "redacted_thinking", "reasoning")
_OPAQUE = ("data", "signature", "encrypted_content", "thoughtSignature", "thought_signature")
_SETTINGS = ("cache_control", "type")
_SAME = str.maketrans(
    {**dict.fromkeys("\u2018\u2019", "'"), **dict.fromkeys("\u201c\u201d", '"')}
    | dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-")
    | dict.fromkeys("*`", "")
)


def normalize(text: str) -> str:
    """Case, line breaks, typographic quotes and Markdown emphasis make no difference."""
    text = unicodedata.normalize("NFKC", text).translate(_SAME).casefold()
    return " ".join(text.split())


def contains(text: str, wanted: str) -> bool:
    """Whether a normalized text has these words. ``50`` is not in ``150`` or ``50.5``."""
    is_number = not any(char.isalpha() or char == "-" for char in wanted)
    is_date = _DATE.fullmatch(wanted) is not None
    start = text.find(wanted)
    while start != -1:
        end = start + len(wanted)
        before, after = text[max(0, start - 2) : start][::-1], text[end : end + 2]
        if is_date and after[:1] == "t" and after[1:].isdecimal():
            after = ""  # the time follows, as in 2027-01-15T09:00
        if not _joined(before, wanted[0], is_number) and not _joined(after, wanted[-1], is_number):
            return True
        start = text.find(wanted, start + 1)
    return False


def _joined(beside: str, edge: str, is_number: bool) -> bool:
    """Whether the characters beside a match belong to the same word or number."""
    if not beside or not _in_word(edge):
        return False
    if _in_word(beside[0]):
        return True
    return is_number and edge.isdecimal() and beside[0] in ".," and beside[1:].isdecimal()


def _in_word(char: str) -> bool:
    # Chinese, Japanese or Thai do not put spaces between words, so nothing can be said there.
    return (char.isalnum() or char == "_") and unicodedata.category(char) != "Lo"


@dataclass(frozen=True, slots=True)
class Outcome:
    """What one conversation says about one fact. Requests are counted from 1."""

    fact: str
    seen: bool = False
    tested: bool = False
    # The last request that had it, and those after it that did not.
    last_seen: int = 0
    lost: tuple[int, ...] = ()
    unreadable: int | None = None


@dataclass(eq=False)
class _Message:
    role: str
    text: str = field(repr=False)
    sure: bool = True  # False if the provider may have removed it before the model read it

    @cached_property
    def identity(self) -> tuple[str, str]:
        return self.role, self.text


@dataclass(eq=False)
class _History:
    """The conversation that one request gives to the model."""

    index: int
    system: tuple[str, ...]
    tools: frozenset[str]
    messages: list[_Message]
    opaque: bool = False  # it has a summary that only the provider can read
    on_server: bool = False  # and these are only the new messages

    @cached_property
    def identities(self) -> set[tuple[str, str]]:
        return {message.identity for message in self.messages}

    def continues(self, earlier: _History) -> bool:
        """The same instructions or tools. A request without either has to repeat a message."""
        if self.tools & earlier.tools:
            return True
        if any(a in b or b in a for a in self.system for b in earlier.system):
            return True
        bare = not (self.tools or self.system or earlier.tools or earlier.system)
        return bare and bool(self.identities & earlier.identities)


def check_history(
    requests: Iterable[tuple[int, Any, bool]], facts: Mapping[str, Sequence[str]]
) -> tuple[list[Outcome], list[int]]:
    """Follow each fact through ``(index, body, history_on_server)``.

    Also returns the requests that stand beside a conversation, such as one that asks for a title.
    """
    conversations: list[list[_History]] = []
    for index, body, on_server in requests:
        history = _read(index, body, on_server)
        same = [c for c in conversations if any(history.continues(h) for h in c)]
        if on_server and not same:  # it has only new messages, so there may be nothing to compare
            same = conversations
        if same:
            same[-1].append(history)
        else:
            conversations.append([history])
    outcomes, beside = [], []
    for conversation in conversations:
        main, aside = _split(conversation)
        beside += aside
        outcomes += [_follow(name, texts, main) for name, texts in facts.items()]
    if len(conversations) > 1:
        beside += [c[0].index for c in conversations if len(c) == 1]
    return outcomes, sorted(beside)


def _split(conversation: list[_History]) -> tuple[list[_History], list[int]]:
    """Take out requests that leave messages out which all come back later.

    A summary replaces messages for good. If they return, that request was not the next step.
    """
    main: list[_History] = []
    aside: list[int] = []
    window: set[tuple[str, str]] = set()
    for position, history in enumerate(conversation):
        if history.on_server:
            window = window | history.identities
        else:
            gone = window - history.identities
            if gone and any(gone <= later.identities for later in conversation[position + 1 :]):
                aside.append(history.index)
                continue
            window = history.identities
        main.append(history)
    return main, aside


def _follow(name: str, texts: Sequence[str], conversation: Iterable[_History]) -> Outcome:
    def has(text: str) -> bool:
        return any(contains(text, wanted) for wanted in texts)

    known: dict[tuple[str, str], bool] = {}  # every request sends most messages again

    def carries(message: _Message) -> bool:
        if message.identity not in known:
            known[message.identity] = has(message.text)
        return known[message.identity]

    window: list[_Message] = []
    pinned = False  # in the instructions, which stay when messages go
    last_seen = 0
    lost: list[int] = []
    tested, unreadable = False, None
    for history in conversation:
        carriers = [message for message in history.messages if carries(message)]
        in_system = any(map(has, history.system))
        present = in_system or any(message.sure for message in carriers)
        if history.on_server:
            window = [*window, *history.messages]
            if present and not lost:
                last_seen = history.index
            continue
        gone = [message for message in window if message.identity not in history.identities]
        if last_seen:
            if present:
                tested = tested or bool(gone if pinned else any(map(carries, gone)))
            elif carriers or history.opaque:
                unreadable = unreadable or history.index
            else:
                lost.append(history.index)
        if present and not lost:
            last_seen = history.index
        window, pinned = history.messages, in_system
    return Outcome(name, last_seen > 0, tested or bool(lost), last_seen, tuple(lost), unreadable)


# Reading requests ------------------------------------------------------------------------------


def _read(index: int, body: Mapping[str, Any], on_server: bool) -> _History:
    system = [
        _text(block)
        for name in _SYSTEM_FIELDS
        # Block by block, because an application may change only one of them.
        for block in (body[name] if isinstance(body.get(name), list) else [body.get(name)])
    ]
    items: Any = next(
        (body[n] for n in ("tool_outputs", "messages", "contents", "input") if body.get(n)), []
    )
    messages: list[_Message] = []
    opaque = False
    clears = _clears_tools(body)
    for item in items if isinstance(items, list) else [items]:
        role = str(item.get("role", "")) if isinstance(item, dict) else "user"
        if role in _SYSTEM:
            system.append(_text(item))
            continue
        content = item.get("content") if isinstance(item, dict) else None
        blocks = content if isinstance(content, list) else []
        summaries = [n for n, b in enumerate([item, *blocks]) if _is_summary(b)]
        if not summaries:
            messages.append(_Message(role, _text(item), not (clears and _is_tool(item, blocks))))
            continue
        summary = [item, *blocks][summaries[-1]]
        if "content" in summary:  # Anthropic. The API drops what comes before it
            messages = [_Message(role, _text(summary["content"]))]
        else:  # OpenAI. It is encrypted, and what comes before it may be dropped
            messages = [_Message(m.role, m.text, sure=False) for m in messages]
            opaque = True
        if rest := blocks[summaries[-1] :]:
            messages.append(_Message(role, _text(rest)))
    return _History(
        index,
        tuple(filter(None, system)),
        frozenset(_tool_names(body)),
        [message for message in messages if message.text],
        opaque,
        on_server,
    )


def _is_summary(block: Any) -> bool:
    """A summary by the provider. Without content, Anthropic's is one that failed."""
    if not isinstance(block, dict) or block.get("type") != "compaction":
        return False
    return "content" not in block or block["content"] is not None


def _is_tool(item: Any, blocks: Sequence[Any]) -> bool:
    kinds = [b.get("type") for b in (item, *blocks) if isinstance(b, dict)]
    return any(kind in ("tool_use", "tool_result") for kind in kinds)


def _clears_tools(body: Mapping[str, Any]) -> bool:
    """Anthropic can remove old tool results on its side, although the request still has them."""
    management = body.get("context_management")
    edits = management.get("edits") if isinstance(management, dict) else None
    return isinstance(edits, list) and any(
        isinstance(edit, dict) and str(edit.get("type")).startswith("clear_tool") for edit in edits
    )


def _tool_names(body: Mapping[str, Any]) -> Iterator[str]:
    tools = body.get("tools")
    if isinstance(config := body.get("toolConfig"), dict):  # Bedrock
        tools = tools or config.get("tools")
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            continue
        declared = tool.get("functionDeclarations") or tool.get("function_declarations")
        inner = declared if isinstance(declared, list) else [tool, *tool.values()]
        yield from (
            d["name"] for d in inner if isinstance(d, dict) and isinstance(d.get("name"), str)
        )


def _text(value: Any) -> str:
    return _SEPARATOR.join(filter(None, map(normalize, _strings(value))))


def _strings(value: Any, *, is_data: bool = False) -> Iterator[str]:
    """Every text and number the model reads, with JSON in texts decoded."""
    if isinstance(value, str):
        yield value
        if (parsed := parse_container(value)) is not None:
            yield from _strings(parsed, is_data=True)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, int | float):
        yield canonical(value)
    elif isinstance(value, list):
        for member in value:
            yield from _strings(member, is_data=is_data)
    elif isinstance(value, dict):
        if not is_data and (value.get("type") in _THOUGHTS or value.get("thought") is True):
            return
        for key, member in value.items():
            if is_data:
                yield key
            elif key in _OPAQUE or key in _SETTINGS or key == "role":
                continue
            data = is_data or key in ("input", "arguments", "args", "response", "json")
            yield from _strings(member, is_data=data)
