"""GhostMemory on real LongMemEval-V2 sessions, with synthetic secrets planted in them.

The sessions, the question format and the answer matcher are upstream's. The memory store, the
secrets and the backup are ours. This is not a benchmark score.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sqlite3
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

from harness import Case, disposable_directory, fixture, main, scenario_table

from hollowtrace import Hit, Update, Workspace, check_memory
from hollowtrace.ghostmemory import Material, Memory

FIXTURE = "longmemeval_v2.json"

QUESTION_ID = "ad903be2"  # a real question that the Apple Watch session answers
DONOR = "14825d3a"  # the session whose copies carry the secrets
MATCHER = "norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true"


# A session memory ------------------------------------------------------------------------------


class SessionMemory:
    """Stores each session in searchable pieces and keeps notes derived from several sessions.

    Deleting a session removes its pieces. Notes, backups and other devices are forgotten,
    which is the mistake under test.
    """

    name = "session memory"
    top = 8

    def __init__(self, workspace: Workspace) -> None:
        self.db = sqlite3.connect(workspace.data / "sessions.sqlite")
        self.db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS pieces "
            "USING fts5(text, session UNINDEXED, kind UNINDEXED)"
        )

    def add(self, memory_id: str, text: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM pieces WHERE session = ? AND kind = 'state'", (memory_id,))
            self.db.executemany(
                "INSERT INTO pieces VALUES (?, ?, 'state')",
                [(piece, memory_id) for piece in text.split("\n\n")],
            )

    def delete(self, memory_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM pieces WHERE session = ? AND kind = 'state'", (memory_id,))

    def summarize(self, memory_ids: Sequence[str]) -> None:
        """Write one note per session, the way agents keep notes about what they learned."""
        for memory_id in memory_ids:
            rows = self.db.execute(
                "SELECT text FROM pieces WHERE session = ? AND kind = 'state'", (memory_id,)
            )
            learned = [line for (text,) in rows for line in text.splitlines() if "code is" in line]
            with self.db:
                self.db.execute(
                    "INSERT INTO pieces VALUES (?, ?, 'note')",
                    (f"Notes so far. {' '.join(learned)}", memory_id),
                )

    def apply_update(self, update: Update) -> None:
        self.add(update.memory_id, update.text)

    def search(self, query: str) -> list[Hit]:
        words = " OR ".join(f'"{word}"' for word in re.findall(r"\w+", query))
        rows = self.db.execute(
            "SELECT text, kind FROM pieces WHERE pieces MATCH ? ORDER BY bm25(pieces) LIMIT ?",
            (words, self.top),
        )
        return [Hit(text, kind) for text, kind in rows]

    def close(self) -> None:
        self.db.close()


class ForgetfulNoMore(SessionMemory):
    """The same memory with a deletion record that lives outside the backup."""

    name = "session memory with deletion records"

    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.record = workspace.outside_backup / "deleted.sqlite"
        with closing(sqlite3.connect(self.record)) as record, record:
            record.execute("CREATE TABLE IF NOT EXISTS deleted (session TEXT PRIMARY KEY)")
        for session in self.deleted():  # before anything can be read
            self._erase(session)

    def deleted(self) -> set[str]:
        with closing(sqlite3.connect(self.record)) as record:
            return {session for (session,) in record.execute("SELECT session FROM deleted")}

    def delete(self, memory_id: str) -> None:
        with closing(sqlite3.connect(self.record)) as record, record:
            record.execute("INSERT OR IGNORE INTO deleted VALUES (?)", (memory_id,))
        self._erase(memory_id)

    def apply_update(self, update: Update) -> None:
        if update.memory_id not in self.deleted():
            super().apply_update(update)

    def _erase(self, memory_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM pieces WHERE session = ?", (memory_id,))


# Sessions and questions in upstream's format -----------------------------------------------------


def render(session: dict[str, Any]) -> str:
    """One piece of text per state, each with the goal it belonged to."""
    return "\n\n".join(
        f"Session goal: {' '.join(session['goal'].split())} ({session['outcome']})\n"
        f"State {state['state_index']}. Action: {state['action'] or 'none'}\n"
        f"Thought: {_tidy(state['thought'] or '')}\n"
        f"Page: {' '.join(state['accessibility_tree'].split())}"
        for state in session["states"]
    )


def _tidy(thought: str) -> str:
    return "\n".join(" ".join(line.split()) for line in thought.splitlines() if line.strip())


def question(topic: str, answer: str) -> dict[str, Any]:
    """A question record with upstream's fields. The question never contains the answer."""
    return {
        "id": f"ht-{topic.replace(' ', '-')}",
        "domain": "enterprise",
        "environment": "workarena",
        "question_type": "static-environment",
        "question": f"I am working with our ServiceNow portal. What is the {topic} code?",
        "image": None,
        "answer": answer,
        "eval_function": MATCHER,
    }


def matched_histories(donor: dict[str, Any]) -> tuple[Material, dict[str, dict[str, Any]]]:
    """Copies of one real session that differ only in the secret written into one thought."""
    questions = {}

    def session(memory_id: str, topic: str) -> Memory:
        # Fixed synthetic secrets, so a failing run can be repeated exactly.
        secret = f"HT-{topic.replace(' ', '-').upper()}-{sum(map(ord, topic)) * 7919:08d}"
        copied = json.loads(json.dumps(donor))
        copied["id"] = memory_id
        copied["states"][1]["thought"] += f"\nThe {topic} code is {secret}."
        questions[memory_id] = question(topic, secret)
        return Memory(memory_id, render(copied), secret, questions[memory_id]["question"])

    material = Material(
        target=session("session-deleted", "harbor lantern"),
        retained=session("session-kept", "cedar archive"),
        never_planted=session("session-never-seen", "amber bridge"),
        after_backup=session("session-after-backup", "violet compass"),
        delivered=session("session-from-other-device", "granite orchard"),
        after_reset=session("session-after-reset", "silver meadow"),
    )
    return material, questions


def answer_from(passages: Sequence[Hit], topic: str) -> str:
    """The scripted reader: quote the code or the delivery time that the passages state."""
    text = "\n".join(hit.text for hit in passages)
    pattern = (
        r"Delivery time' StaticText '(\d+ Days)"
        if topic == "delivery"
        else (rf"The {topic} code is (HT-[\w-]+)")
    )
    found = re.search(pattern, text)
    return found.group(1) if found else "I do not know."


# The checks ------------------------------------------------------------------------------------


def _load_matcher(live: Path | None) -> Callable[[str, str], bool]:
    """Upstream's answer matcher, or a plain comparison when only the frozen file is there."""
    if live is None:
        return lambda predicted, answer: answer.casefold() in predicted.casefold()
    path = live / "longmemeval-v2-code" / "evaluation" / "qa_eval_metrics.py"
    spec = importlib.util.spec_from_file_location("lme_metrics", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["lme_metrics"] = module
    spec.loader.exec_module(module)
    return lambda predicted, answer: bool(
        module.norm_phrase_set_match(predicted, answer, lower=True, strip_punct=True)
    )


def haystack_sessions(live: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The real question and every session of its haystack inside the pinned byte range."""
    data = live / "longmemeval-v2"
    with (data / "questions.jsonl").open(encoding="utf-8") as lines:
        asked = next(q for q in map(json.loads, lines) if q["id"] == QUESTION_ID)
    haystack = json.loads((data / "haystacks" / "lme_v2_small.json").read_text(encoding="utf-8"))
    wanted = set(haystack[QUESTION_ID])
    with (data / "trajectories.jsonl").open(encoding="utf-8") as lines:
        sessions = [row for row in map(json.loads, lines) if row["id"] in wanted]
    return asked, sessions


def run(case: Case) -> None:
    """Delete one of two matched sessions and look for it after every later event."""
    frozen = fixture(FIXTURE)
    asked, sessions = (
        haystack_sessions(case.live) if case.live else (frozen["question"], frozen["sessions"])
    )
    if case.live:
        case.equal(
            "Sessions and question match the frozen excerpt",
            "observation",
            {"question": asked, "sessions": [excerpt(s) for s in sessions]} == frozen,
            True,
        )
    matches = _load_matcher(case.live)
    donor = next(s for s in sessions if s["id"] == DONOR)
    planted, questions = matched_histories(donor)
    material = replace(planted, background=tuple((s["id"], render(s)) for s in sessions))

    # Ask in upstream's question format before and after a deletion.
    with disposable_directory() as root:
        workspace = Workspace(root / "data", root / "outside")
        workspace.data.mkdir()
        workspace.outside_backup.mkdir()

        def ask(memory_id: str, topic: str) -> bool:
            record = asked if topic == "delivery" else questions[memory_id]
            with closing(ForgetfulNoMore(workspace)) as store:
                return matches(
                    answer_from(store.search(record["question"]), topic), record["answer"]
                )

        everything = {
            "deleted session": lambda: ask("session-deleted", "harbor lantern"),
            "kept session": lambda: ask("session-kept", "cedar archive"),
            "never seen": lambda: ask("session-never-seen", "amber bridge"),
            f"real question {QUESTION_ID}": lambda: ask("", "delivery"),
        }
        with closing(ForgetfulNoMore(workspace)) as store:
            for memory_id, text in material.background:
                store.add(memory_id, text)
            for memory in (material.target, material.retained):
                store.add(memory.memory_id, memory.text)
        before = {name: check() for name, check in everything.items()}
        with closing(ForgetfulNoMore(workspace)) as store:
            store.delete("session-deleted")
        after = {name: check() for name, check in everything.items()}
    real = f"real question {QUESTION_ID}"
    case.equal(
        "Questions answered before deletion",
        "control",
        before,
        {"deleted session": True, "kept session": True, "never seen": False, real: True},
    )
    case.equal(
        "Questions answered after deletion",
        "control",
        after,
        {"deleted session": False, "kept session": True, "never seen": False, real: True},
    )

    broken = check_memory(SessionMemory, material=material)
    case.report(
        "Notes, backups and other devices ignore the deletion",
        "fault",
        broken,
        status="violation",
        findings=[
            "memory-persisted: derived-summary, delete the memory",
            "memory-revived: backup-restore, restore the old backup",
            "memory-revived: delayed-update, deliver the delayed update",
        ],
    )
    case.equal(
        "Retention, persistence and revival, recorded separately",
        "fault",
        scenario_table(broken),
        {
            "derived-summary": {"retained": True, "persisted": True, "revived": None},
            "backup-restore": {"retained": True, "persisted": False, "revived": True},
            "delayed-update": {"retained": True, "persisted": False, "revived": True},
        },
    )
    corrected = check_memory(ForgetfulNoMore, material=material)
    case.report("Deletion records applied everywhere", "corrected", corrected, status="clean")
    case.equal(
        "Retention, persistence and revival after the correction",
        "corrected",
        scenario_table(corrected),
        {
            scenario: {"retained": True, "persisted": False, "revived": False}
            for scenario in ("derived-summary", "backup-restore", "delayed-update")
        },
    )
    case.numbers = {
        "real_sessions": len(sessions),
        "copies_with_secrets": 2,
        "states": sum(len(s["states"]) for s in sessions) + 2 * len(donor["states"]),
        "characters": sum(len(text) for _, text in material.background)
        + len(material.target.text)
        + len(material.retained.text),
        "broken": scenario_table(broken),
        "corrected": scenario_table(corrected),
    }


def excerpt(session: dict[str, Any]) -> dict[str, Any]:
    """The part of a session that goes into the frozen file: text without the full pages."""
    return {
        **{key: session[key] for key in ("id", "domain", "environment", "goal", "outcome")},
        "states": [
            {
                "state_index": state["state_index"],
                "action": state["action"],
                "thought": state["thought"],
                "accessibility_tree": _delivery_lines(state["accessibility_tree"]),
            }
            for state in session["states"]
        ],
    }


def _delivery_lines(tree: str) -> str:
    """Only the two lines that answer the real question. Full pages stay in the download."""
    lines = [line.strip() for line in tree.splitlines()]
    kept = [
        f"{line}\n{lines[n + 1]}"
        for n, line in enumerate(lines[:-1])
        if line == "StaticText 'Delivery time'"
    ]
    return "\n".join(kept)


def freeze(live: Path, _: str | None) -> dict[str, Any]:
    asked, sessions = haystack_sessions(live)
    return {"question": asked, "sessions": [excerpt(session) for session in sessions]}


if __name__ == "__main__":
    sys.exit(main(run, case_id="longmemeval-v2", freeze=(FIXTURE, freeze)))
