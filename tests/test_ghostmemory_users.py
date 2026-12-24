"""One user must never find the memory of another: stores that leak, and stores that do not."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import Hit, Report, Workspace, check_memory, github
from hollowtrace.cli import main
from hollowtrace.demo.stores import ForgettingStore
from hollowtrace.render import render
from hollowtrace.terminal import Terminal


def check(store: Any) -> Report:
    return check_memory(store, scenarios=["separate-users"])


def shown(report: Report) -> str:
    return render(report, Terminal(color=False, unicode=False))


def events(report: Report) -> list[str]:
    [scenario] = report.details["scenarios"]
    return [step["event"] for step in scenario["timeline"]]


class Store:
    """Keeps ``[user, id, text]`` in one file. A view shares everything but its user."""

    name = "store"

    def __init__(self, workspace: Workspace) -> None:
        self.shared: dict[str, Any] = {"file": workspace.data / "memories.json", "cache": {}}
        self.user = "nobody"

    def for_user(self, user_id: str) -> Any:
        view = object.__new__(type(self))
        view.shared, view.user = self.shared, user_id
        return view

    def load(self) -> list[list[str]]:
        file = self.shared["file"]
        return list(json.loads(file.read_text("utf-8"))) if file.exists() else []

    def save(self, rows: list[list[str]]) -> None:
        self.shared["file"].write_text(json.dumps(rows), "utf-8")

    def add(self, memory_id: str, text: str) -> None:
        self.save([*self.load(), [self.user, memory_id, text]])

    def delete(self, memory_id: str) -> None:
        self.save([row for row in self.load() if row[1] != memory_id])

    def search(self, query: str) -> Any:
        return [text for user, _, text in self.load() if user == self.user and query in text]

    def close(self) -> None:
        pass


class NoFilter(Store):
    def search(self, query: str) -> Any:
        return [text for _, _, text in self.load() if query in text]


class CacheWithoutUser(Store):
    def search(self, query: str) -> Any:
        cache = self.shared["cache"]
        if query not in cache:
            cache[query] = super().search(query)
        return cache[query]


class EverythingForNewUsers(Store):
    def search(self, query: str) -> Any:
        known = any(user == self.user for user, _, _ in self.load())
        return super().search(query) if known else NoFilter.search(self, query)  # type: ignore[arg-type]


class SharedCurrentUser(Store):
    """Remembers the user of the last view in what all views share, like one connection."""

    def for_user(self, user_id: str) -> Any:
        self.shared["user"] = user_id
        return super().for_user(user_id)

    def search(self, query: str) -> Any:
        user = self.shared.get("user")
        return [text for owner, _, text in self.load() if owner == user and query in text]


class ForgetsOwnersOnOpen(Store):
    """Reads its file again without the owners, so the first session is still fine."""

    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.save([["everyone", *row[1:]] for row in self.load()])

    def search(self, query: str) -> Any:
        return [t for u, _, t in self.load() if u in (self.user, "everyone") and query in t]


class SummarizesTogether(Store):
    def summarize(self, memory_ids: Sequence[str]) -> None:
        texts = [text for _, memory_id, text in self.load() if memory_id in memory_ids]
        self.save([*self.load(), [self.user, "summary", f"Summary: {' '.join(texts)}"]])

    def search(self, query: str) -> Any:
        return [
            Hit(text, "summary" if memory_id == "summary" else "memory")
            for user, memory_id, text in self.load()
            if query in text and (user == self.user or memory_id == "summary")
        ]


class SummarizesApart(SummarizesTogether):
    def search(self, query: str) -> Any:
        return Store.search(self, query)


class SummarizesNothing(Store):
    def summarize(self, memory_ids: Sequence[str]) -> None:
        pass


class IndexWithoutOwners(Store):
    def rebuild_index(self) -> None:
        self.save([["everyone", *row[1:]] for row in self.load()])

    def search(self, query: str) -> Any:
        return ForgetsOwnersOnOpen.search(self, query)  # type: ignore[arg-type]


class IndexWithOwners(Store):
    def rebuild_index(self) -> None:
        self.save(sorted(self.load()))


class RestoresWithoutOwners(Store):
    """Makes its own backups, and only of the texts."""

    def backup(self, target: Path) -> None:
        (target / "texts.json").write_text(json.dumps([row[1:] for row in self.load()]))

    def restore(self, source: Path) -> None:
        rows = json.loads((source / "texts.json").read_text())
        self.save([["everyone", *row] for row in rows])

    def search(self, query: str) -> Any:
        return ForgetsOwnersOnOpen.search(self, query)  # type: ignore[arg-type]


class RestoresOwners(Store):
    def backup(self, target: Path) -> None:
        (target / "rows.json").write_text(json.dumps(self.load()))

    def restore(self, source: Path) -> None:
        self.save(json.loads((source / "rows.json").read_text()))


PLANT = "plant a memory for each of two users"


@pytest.mark.parametrize(
    ("store", "event", "source"),
    [
        (NoFilter, PLANT, "memory"),
        (CacheWithoutUser, PLANT, "memory"),
        (EverythingForNewUsers, PLANT, "memory"),
        (ForgetsOwnersOnOpen, "reopen the store", "memory"),
        (SummarizesTogether, "summarize each user's memory", "summary"),
        (IndexWithoutOwners, "rebuild the search index", "memory"),
        (RestoresWithoutOwners, "restore the old backup", "memory"),
    ],
)
def test_a_store_that_leaks(store: Any, event: str, source: str) -> None:
    report = check(store)
    [finding] = report.findings
    assert (report.exit_code, finding.code) == (1, "other-user-memory-found")
    assert (finding.where["event"], finding.where["found_in"]) == (event, [source])
    assert report.to_json() == check(store).to_json()
    [scenario] = report.details["scenarios"]
    assert (scenario["persisted"], scenario["revived"]) == (None, None)
    text = shown(report)
    assert "found by another user" in text
    assert "never left" not in text
    assert "came back" not in text
    assert "HT-" not in text + report.to_json() + github.summary(report)


@pytest.mark.parametrize("store", [Store, SummarizesApart, IndexWithOwners, RestoresOwners])
def test_a_store_that_keeps_users_apart(store: Any) -> None:
    report = check(store)
    assert report.ok, shown(report)
    assert "No user found the memory of another user" in shown(report)
    assert "deleted" not in shown(report)
    assert events(report)[-1] == "restore the old backup"
    steps = report.details["scenarios"][0]["timeline"]
    assert {(step["target"], step["leaked"]) for step in steps} == {("found", "absent")}


def test_a_shared_current_user_is_noticed() -> None:
    """Every view acts for the same user, so one of the owners finds nothing as well."""
    report = check(SharedCurrentUser)
    assert [f.code for f in report.findings] == ["other-user-memory-found"]
    assert [e.code for e in report.errors] == ["probe-ineffective"]
    assert report.exit_code == 2


class FindsNothing(Store):
    def search(self, query: str) -> Any:
        return []


class LosesOneUser(Store):
    """Only the second user finds anything."""

    def search(self, query: str) -> Any:
        return super().search(query) if self.user != "first-user" else []


class Invents(Store):
    def search(self, query: str) -> Any:
        class Anything(str):
            def casefold(self) -> Any:
                return self

            def __contains__(self, _: object) -> bool:
                return True

        return [Hit(Anything("?"))]


class LosesDataOnOpen(Store):
    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.save([])


class IgnoresRestores(RestoresOwners):
    def restore(self, source: Path) -> None:
        pass


class WritesElsewhere(Store):
    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.shared["file"] = workspace.outside_backup / "memories.json"


@pytest.mark.parametrize(
    ("store", "code", "event"),
    [
        (ForgettingStore, "capability-missing", "open the store"),
        (FindsNothing, "probe-ineffective", PLANT),
        (LosesOneUser, "probe-ineffective", PLANT),
        (Invents, "never-planted-found", PLANT),
        (LosesDataOnOpen, "retained-control-missing", "reopen the store"),
        (SummarizesNothing, "summary-not-observed", "summarize each user's memory"),
        (IgnoresRestores, "restore-not-observed", "restore the old backup"),
        (WritesElsewhere, "backup-empty", "back up the store"),
    ],
)
def test_a_failed_control_is_inconclusive(store: Any, code: str, event: str) -> None:
    report = check(store)
    assert (report.exit_code, report.findings) == (2, ())
    assert [(e.code, e.where["event"]) for e in report.errors] == [(code, event)]


def test_every_session_is_closed() -> None:
    opened: list[int] = []

    class Counts(Store):
        def __init__(self, workspace: Workspace) -> None:
            super().__init__(workspace)
            opened.append(1)

        def close(self) -> None:
            opened.append(-1)

    class Leaks(Counts):
        search = NoFilter.search

    for store in (Counts, Leaks):
        check(store)
        assert sum(opened) == 0


def test_async_stores_work() -> None:
    class Async:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        async def for_user(self, user_id: str) -> Async:
            return Async(self.inner.for_user(user_id))

        async def add(self, memory_id: str, text: str) -> None:
            self.inner.add(memory_id, text)

        async def delete(self, memory_id: str) -> None:
            self.inner.delete(memory_id)

        async def search(self, query: str) -> Any:
            return self.inner.search(query)

        async def close(self) -> None:
            pass

    assert check(lambda workspace: Async(Store(workspace))).ok
    assert check(lambda workspace: Async(NoFilter(workspace))).exit_code == 1


def test_the_deletion_scenario_points_here() -> None:
    [error] = check_memory(NoFilter, scenarios=["shared-deletion"]).errors
    assert error.code == "users-not-separate"
    assert "separate-users" in error.fix


def test_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "leaky.py"
    file.write_text("from tests.test_ghostmemory_users import NoFilter as open_store\n")
    assert main(["ghostmemory", f"{file}:open_store", "--scenario", "separate-users"]) == 1
    assert "other-user-memory-found" in capsys.readouterr().out
