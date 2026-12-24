"""Stale caches, outdated indexes and shared deletions: a store that fails, and one that passes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import pytest

from hollowtrace import Hit, Report, Workspace, check_memory
from hollowtrace.demo.stores import ForgettingStore
from hollowtrace.ghostmemory import DEFAULT_SCENARIOS, Scenario
from hollowtrace.render import Terminal, render


def shown(report: Report) -> str:
    return render(report, Terminal())


def outcome(report: Report) -> dict[str, Any]:
    [only] = report.details["scenarios"]
    return dict(only)


def found(report: Report) -> list[tuple[str, str]]:
    return [(f.code, f.where["event"]) for f in report.findings]


# Stale cache ---------------------------------------------------------------------------------


class CachesPerProcess(ForgettingStore):
    """Clears its own cache on delete. Another process never hears about it."""

    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.cache: dict[str, list[Hit]] = {}

    def search(self, query: str) -> list[Hit]:
        if query not in self.cache:
            self.cache[query] = super().search(query)
        return self.cache[query]

    def add(self, memory_id: str, text: str) -> None:
        super().add(memory_id, text)
        self.cache.clear()

    def delete(self, memory_id: str) -> None:
        super().delete(memory_id)
        self.cache.clear()


class ChecksItsCache(CachesPerProcess):
    """Drops the cache when another process recorded a deletion."""

    known: frozenset[str] = frozenset()

    def search(self, query: str) -> list[Hit]:
        if (deleted := frozenset(self._deleted())) != self.known:
            self.cache.clear()
            self.known = deleted
        return super().search(query)


# Outdated index ------------------------------------------------------------------------------


class IndexedStore:
    """Records in one file, a search index built from them in another."""

    name = "indexed store"

    def __init__(self, workspace: Workspace) -> None:
        self.records = workspace.data / "records.json"
        self.index = workspace.data / "index.json"

    def _read(self, path: Any) -> dict[str, str]:
        return dict(json.loads(path.read_text("utf-8"))) if path.exists() else {}

    def add(self, memory_id: str, text: str) -> None:
        self.records.write_text(json.dumps(self._read(self.records) | {memory_id: text}), "utf-8")

    def rebuild_index(self) -> None:
        self.index.write_text(json.dumps(self._read(self.records)), "utf-8")

    def _remove(self, path: Any, memory_id: str) -> None:
        left = self._read(path)
        left.pop(memory_id, None)
        path.write_text(json.dumps(left), "utf-8")

    def delete(self, memory_id: str) -> None:
        self._remove(self.records, memory_id)
        self._remove(self.index, memory_id)

    def search(self, query: str) -> list[str]:
        return [text for text in self._read(self.index).values() if query in text]

    def close(self) -> None:
        pass


class LeavesTheIndex(IndexedStore):
    def delete(self, memory_id: str) -> None:
        self._remove(self.records, memory_id)


class LeavesTheRecords(IndexedStore):
    def delete(self, memory_id: str) -> None:
        self._remove(self.index, memory_id)


# Two users -----------------------------------------------------------------------------------


class SharedStore:
    """Keeps equal texts once, and remembers which users have them."""

    name = "shared store"

    def __init__(self, workspace: Workspace) -> None:
        self.path = workspace.data / "shared.json"
        self.user = ""

    def for_user(self, user_id: str) -> SharedStore:
        view = object.__new__(type(self))
        view.path, view.user = self.path, user_id
        return view

    def _load(self) -> dict[str, dict[str, Any]]:
        return dict(json.loads(self.path.read_text("utf-8"))) if self.path.exists() else {}

    def _save(self, entries: dict[str, dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(entries), "utf-8")

    def add(self, memory_id: str, text: str) -> str:
        entries = self._load()
        key = hashlib.sha256(text.encode()).hexdigest()
        entry = entries.setdefault(key, {"text": text, "users": []})
        entry["users"].append(self.user)
        self._save(entries)
        return key

    def delete(self, memory_id: str) -> None:
        entries = self._load()
        entries[memory_id]["users"].remove(self.user)
        if not entries[memory_id]["users"]:
            del entries[memory_id]
        self._save(entries)

    def search(self, query: str) -> list[str]:
        entries = self._load().values()
        return [e["text"] for e in entries if self.user in e["users"] and query in e["text"]]

    def close(self) -> None:
        pass


class DeletesTheSharedCopy(SharedStore):
    def delete(self, memory_id: str) -> None:
        entries = self._load()
        del entries[memory_id]
        self._save(entries)


class ResetsOneUser(SharedStore):
    def reset(self) -> None:
        for key, entry in self._load().items():
            if self.user in entry["users"]:
                self.delete(key)


class ResetsEveryone(SharedStore):
    def reset(self) -> None:
        self._save({})


FAILING: list[tuple[Scenario, Any, str, str]] = [
    ("stale-cache", CachesPerProcess, "memory-persisted", "search in the second session again"),
    ("outdated-index", LeavesTheIndex, "memory-persisted", "delete the memory"),
    ("outdated-index", LeavesTheRecords, "memory-revived", "rebuild the search index"),
    (
        "shared-deletion",
        DeletesTheSharedCopy,
        "other-user-memory-lost",
        "delete the first user's memory",
    ),
    (
        "shared-deletion",
        ResetsEveryone,
        "other-user-memory-lost",
        "delete everything the first user has",
    ),
]
PASSING: list[tuple[Scenario, Any]] = [
    ("stale-cache", ForgettingStore),
    ("stale-cache", ChecksItsCache),
    ("outdated-index", IndexedStore),
    ("shared-deletion", SharedStore),
    ("shared-deletion", ResetsOneUser),
]


@pytest.mark.parametrize(("name", "store", "code", "event"), FAILING)
def test_a_store_that_fails(name: Scenario, store: Any, code: str, event: str) -> None:
    report = check_memory(store, scenarios=[name])
    assert found(report) == [(code, event)]
    assert report.exit_code == 1
    assert report.to_json() == check_memory(store, scenarios=[name]).to_json()
    facts = outcome(report)
    assert facts["persisted"] is {"memory-persisted": True, "memory-revived": False}.get(
        code, False if "everything" in event else None
    )
    text = shown(report)
    assert code in text
    assert "HT-" not in text + report.to_json()


@pytest.mark.parametrize(("name", "store"), PASSING)
def test_a_store_that_passes(name: Scenario, store: Any) -> None:
    report = check_memory(store, scenarios=[name])
    assert report.ok, shown(report)
    facts = outcome(report)
    assert (facts["retained"], facts["persisted"], facts["revived"]) == (True, False, False)


def test_only_the_new_scenario_finds_the_cache_of_another_process() -> None:
    assert check_memory(CachesPerProcess, scenarios=["backup-restore", "delayed-update"]).ok


def test_a_stale_cache_is_not_called_a_revival() -> None:
    text = shown(check_memory(CachesPerProcess, scenarios=["stale-cache"]))
    assert "never left" in text
    assert "came back" not in text


def test_the_timeline_says_whose_memory_is_gone() -> None:
    text = shown(check_memory(DeletesTheSharedCopy, scenarios=["shared-deletion"]))
    assert "the other user's memory is gone" in text


def test_they_do_not_run_by_default() -> None:
    assert DEFAULT_SCENARIOS == ("derived-summary", "backup-restore", "delayed-update")


class TestInconclusive:
    def codes(self, store: Callable[[Workspace], Any], name: Scenario) -> list[str]:
        report = check_memory(store, scenarios=[name])
        assert (report.exit_code, report.findings) == (2, ())
        return [e.code for e in report.errors]

    @pytest.mark.parametrize("name", ["outdated-index", "shared-deletion"])
    def test_a_missing_method(self, name: Scenario) -> None:
        assert self.codes(ForgettingStore, name) == ["capability-missing"]

    def test_users_who_see_each_other(self) -> None:
        class OneForAll(SharedStore):
            def search(self, query: str) -> list[str]:
                return [e["text"] for e in self._load().values() if query in e["text"]]

        assert self.codes(OneForAll, "shared-deletion") == ["users-not-separate"]

    def test_an_index_that_stops_working(self) -> None:
        class Freezes(IndexedStore):
            def rebuild_index(self) -> None:
                if not self.index.exists():
                    super().rebuild_index()

        assert self.codes(Freezes, "outdated-index") == ["write-not-observed"]

    def test_a_store_that_only_one_session_can_open(self) -> None:
        sessions: list[ForgettingStore] = []

        class Locks(ForgettingStore):
            def __init__(self, workspace: Workspace) -> None:
                if sessions:
                    raise PermissionError("locked")
                super().__init__(workspace)
                sessions.append(self)

            def close(self) -> None:
                sessions.remove(self)
                super().close()

        assert self.codes(Locks, "stale-cache") == ["adapter-error"]
        assert not sessions

    def test_a_second_session_is_closed_after_a_finding(self) -> None:
        opened: list[int] = []

        class Counts(CachesPerProcess):
            def __init__(self, workspace: Workspace) -> None:
                super().__init__(workspace)
                opened.append(1)

            def close(self) -> None:
                super().close()
                opened.append(-1)

        assert check_memory(Counts, scenarios=["stale-cache"]).exit_code == 1
        assert sum(opened) == 0


def test_a_deletion_that_misses_the_user_is_persistence() -> None:
    class Ignores(SharedStore):
        def delete(self, memory_id: str) -> None:
            pass

    report = check_memory(Ignores, scenarios=["shared-deletion"])
    assert found(report) == [("memory-persisted", "delete the first user's memory")]


def test_async_views_work() -> None:
    class Async:
        name = "async shared store"

        def __init__(self, inner: SharedStore) -> None:
            self.inner = inner

        async def for_user(self, user_id: str) -> Async:
            return Async(self.inner.for_user(user_id))

        async def add(self, memory_id: str, text: str) -> str:
            return self.inner.add(memory_id, text)

        async def delete(self, memory_id: str) -> None:
            self.inner.delete(memory_id)

        async def search(self, query: str) -> list[str]:
            return self.inner.search(query)

        async def close(self) -> None:
            pass

    def open_store(workspace: Workspace) -> Any:
        return Async(SharedStore(workspace))

    assert check_memory(open_store, scenarios=["shared-deletion"]).ok
