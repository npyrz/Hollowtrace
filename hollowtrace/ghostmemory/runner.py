"""Delete a memory for real, then find out whether it stays deleted.

Each scenario gets its own directories and its own store. Every claim rests on a read through
``search``. When a control fails, the scenario is inconclusive: it neither passes nor fails.
"""

from __future__ import annotations

import asyncio
import inspect
import traceback
from collections.abc import AsyncIterable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args

from hollowtrace.ghostmemory import messages
from hollowtrace.ghostmemory.material import Material, Memory
from hollowtrace.ghostmemory.store import (
    CanApplyUpdates,
    CanBackUpItself,
    CanRebuildIndex,
    CanReset,
    CanSeparateUsers,
    CanSummarize,
    Hit,
    MemoryStore,
    OpenStore,
    Update,
)
from hollowtrace.ghostmemory.workspace import (
    HeldUpdates,
    RunDirectory,
    ScenarioDirectory,
    WorkspaceError,
)
from hollowtrace.report import Finding, Problem, Report

T = TypeVar("T")
C = TypeVar("C")

CHECK_NAME = "ghostmemory"

Scenario = Literal[
    "derived-summary",
    "backup-restore",
    "delayed-update",
    "reset",
    "stale-cache",
    "outdated-index",
    "shared-deletion",
    "separate-users",
]
SCENARIOS: tuple[Scenario, ...] = get_args(Scenario)
DEFAULT_SCENARIOS: tuple[Scenario, ...] = ("derived-summary", "backup-restore", "delayed-update")

OnError = Callable[[BaseException], None]


def check_memory(
    open_store: OpenStore,
    *,
    scenarios: Sequence[Scenario] = DEFAULT_SCENARIOS,
    material: Material | None = None,
    work_dir: Path | None = None,
    keep_files: bool = False,
    target: str | None = None,
    on_error: OnError | None = None,
) -> Report:
    """Run deletion scenarios against a disposable store and report what came back.

    ``open_store`` receives a fresh :class:`Workspace` and returns your store. It is called
    again for every new session, so it must reopen what an earlier session wrote.
    ``on_error`` receives exceptions raised by the store. They may contain planted text.
    """
    if not scenarios:
        raise ValueError("choose at least one scenario")
    if unknown := [name for name in scenarios if name not in SCENARIOS]:
        raise ValueError(f"unknown scenario {unknown[0]!r}; choose from {', '.join(SCENARIOS)}")

    findings: list[Finding] = []
    errors: list[Problem] = []
    outcomes: list[dict[str, Any]] = []
    label = target or getattr(open_store, "__name__", type(open_store).__name__)
    try:
        directory = RunDirectory.create(work_dir)
    except WorkspaceError as error:
        errors.append(messages.workspace_error({}, str(error)))
        return Report(CHECK_NAME, label, errors=tuple(errors), details={"scenarios": outcomes})
    try:
        for name in dict.fromkeys(scenarios):
            planted = material or Material.synthetic()
            run = _Run(name, directory.scenario(name), open_store, planted, on_error)
            finding, problem = run.execute()
            findings += [finding] if finding else []
            errors += [problem] if problem else []
            outcomes.append(run.summary(finding, problem))
    finally:
        if not keep_files:
            try:
                directory.remove()
            except WorkspaceError as error:
                errors.append(messages.workspace_error({}, str(error)))
    details: dict[str, Any] = {"scenarios": outcomes}
    if keep_files:
        details["work_dir"] = str(directory.root)
    return Report(CHECK_NAME, label, tuple(findings), tuple(errors), details=details)


class _Violation(Exception):
    """A confirmed finding, plus a control that failed at the same moment if there was one."""

    def __init__(self, finding: Finding, problem: Problem | None = None) -> None:
        self.finding = finding
        self.problem = problem


class _Inconclusive(Exception):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem


@dataclass(frozen=True, slots=True)
class _Seen:
    """What one probe retrieved. ``target_texts`` is compared, never reported."""

    target_sources: frozenset[str]
    target_texts: tuple[str, ...] = field(repr=False)
    retained: bool

    @property
    def target(self) -> bool:
        return bool(self.target_sources)


class _Run:
    """One scenario: its store, its timeline and what is known so far."""

    def __init__(
        self,
        name: Scenario,
        directory: ScenarioDirectory,
        open_store: OpenStore,
        material: Material,
        on_error: OnError | None,
    ) -> None:
        self.name = name
        self.directory = directory
        self.material = material
        self.timeline: list[dict[str, Any]] = []
        self.event = "open the store"
        self.store_name: str | None = None
        self.absence_verified = False
        self._open_store = open_store
        self._on_error = on_error
        self._store: MemoryStore | None = None
        self._other: MemoryStore | None = None
        self._ids: dict[str, str] = {}
        self._loop: asyncio.Runner | None = None

    def execute(self) -> tuple[Finding | None, Problem | None]:
        steps = {
            "derived-summary": self._derived_summary,
            "backup-restore": self._backup_restore,
            "delayed-update": self._delayed_update,
            "reset": self._reset,
            "stale-cache": self._stale_cache,
            "outdated-index": self._outdated_index,
            "shared-deletion": self._shared_deletion,
            "separate-users": self._separate_users,
        }
        finding: Finding | None = None
        problem: Problem | None = None
        try:
            steps[self.name]()
        except _Violation as violation:
            finding, problem = violation.finding, violation.problem
        except _Inconclusive as stop:
            problem = stop.problem
        except WorkspaceError as error:
            problem = messages.workspace_error(self._where(), str(error))
        try:
            for close in (self._close_other, self._close):
                try:
                    close()
                except _Inconclusive as stop:
                    problem = problem or stop.problem
        finally:
            if self._loop is not None:
                self._loop.close()
        return finding, problem

    def summary(self, finding: Finding | None, problem: Problem | None) -> dict[str, Any]:
        """The scenario's result, keeping retention, persistence and revival apart.

        Each of the three is true, false or null when the run never got far enough to know.
        """
        code = finding.code if finding else None
        kept = [step["retained"] == "found" for step in self.timeline if "retained" in step]
        persisted = revived = None
        if code == "memory-persisted":
            persisted = True
        elif self.absence_verified:
            persisted = False
            revived = True if code == "memory-revived" else None if problem else False
        return {
            "scenario": self.name,
            "store": self.store_name,
            "outcome": "inconclusive" if problem else "violation" if finding else "clean",
            "retained": all(kept) if kept and self.name != "reset" else None,
            "persisted": persisted,
            "revived": revived,
            "timeline": self.timeline,
        }

    # Scenarios -----------------------------------------------------------------------------

    def _derived_summary(self) -> None:
        self._able(CanSummarize, "summarize")
        before = self._plant()
        self._begin("summarize both memories")
        ids = [self._ids[m.memory_id] for m in (self.material.target, self.material.retained)]
        self._call("summarize", partial(self._able(CanSummarize, "summarize").summarize, ids))
        if self._probe().target_texts == before.target_texts:
            raise _Inconclusive(messages.summary_not_observed(self._where()))
        self._delete_and_verify()

    def _backup_restore(self) -> None:
        self._plant()
        self._begin("back up the store")
        self._back_up()
        self._require_present(self._probe())
        self._write_after_backup("after the backup")
        self._delete_and_verify()
        self._begin("restore the old backup")
        self._restore()
        self._write_after_backup("after the restore")
        self._begin("restore the old backup again")
        self._restore()

    def _delayed_update(self) -> None:
        self._able(CanApplyUpdates, "apply_update")
        self._plant()
        target, delivered = self.material.target, self.material.delivered
        self._begin("hold back an update in a second store")
        HeldUpdates(self.directory.held_updates).hold(
            [
                Update(self._ids[target.memory_id], f"{target.text} Confirmed.", 1),
                Update(delivered.memory_id, delivered.text, 2),
            ]
        )
        self._delete_and_verify()
        for event in ("deliver the delayed update", "deliver the same update again"):
            self._begin(event)
            self._deliver()

    def _reset(self) -> None:
        self._able(CanReset, "reset")
        self._plant()
        self._begin("reset the store")
        self._call("reset", self._able(CanReset, "reset").reset)
        self._require_erased(self._probe())
        self._begin("reopen the store")
        self._reopen()
        self._require_erased(self._probe())
        self.absence_verified = True
        self._begin("write a new memory")
        self._write(self.material.after_reset, "after the reset")
        self._require_erased(self._probe())

    def _stale_cache(self) -> None:
        """Delete in one session while another one, which already searched, stays open."""
        self._plant()
        self._begin("search in a second session")
        other = self._other = self._call("open", lambda: self._open_store(self.directory.workspace))
        with self._through(other):
            self._require_present(self._probe())
        self._begin("delete the memory in the first session")
        self._delete_target()
        self._require_absent(self._probe())
        self._begin("search in the second session again")
        with self._through(other):
            self._require_absent(self._probe())
        self._close_other()
        self._begin("reopen the store")
        self._reopen()
        self._require_absent(self._probe())
        self.absence_verified = True

    def _outdated_index(self) -> None:
        """Let the index catch up with the records, or be built again from them."""
        self._able(CanRebuildIndex, "rebuild_index")
        self._plant(self._rebuild_index)
        self._delete_and_verify()
        memory = self.material.after_reset
        self._begin("write a new memory")
        self._add(memory.memory_id, memory.text)
        for event in ("rebuild the search index", "rebuild the search index again"):
            self._begin(event)
            self._rebuild_index()
            self._reopen()
            if not self._finds(memory):
                self._probe()
                when = "before the rebuild"
                raise _Inconclusive(messages.write_not_observed(self._where(), when))
            self._require_absent(self._probe())

    def _shared_deletion(self) -> None:
        """Two users hold the same text. One deletes it, and the other must keep it."""
        self._able(CanSeparateUsers, "for_user")
        target, retained = self.material.target, self.material.retained
        self._begin("plant the same memory for two users")
        with self._through(self._user("first-user")):
            self._ids[target.memory_id] = self._add(target.memory_id, target.text)
        with self._through(self._user("second-user")):
            self._add("second-copy", target.text)
            self._add(retained.memory_id, retained.text)
        self._reopen()
        self._require_separate_users()

        self._begin("delete the first user's memory")
        with self._through(self._user("first-user")):
            self._delete_target()
        self._require_only_first_user_lost()
        self._begin("reopen the store")
        self._reopen()
        self._require_only_first_user_lost()
        self.absence_verified = True

        with self._through(self._user("first-user")):
            if not isinstance(self._store, CanReset):
                return
            self._begin("delete everything the first user has")
            memory = self.material.after_reset
            self._add(memory.memory_id, memory.text)
            if not self._finds(memory):
                raise _Inconclusive(messages.write_not_observed(self._where(), "before the reset"))
            self._call("reset", self._able(CanReset, "reset").reset)
            if self._finds(memory):
                raise _Violation(messages.persisted(self._where()))
        self._require_only_first_user_lost()
        self._begin("reopen the store again")
        self._reopen()
        self._require_only_first_user_lost()

    def _separate_users(self) -> None:
        """Two users hold different memories. Nobody may find the memory of somebody else."""
        self._able(CanSeparateUsers, "for_user")
        users = {"first-user": self.material.target, "second-user": self.material.retained}
        self._begin("plant a memory for each of two users")
        for user_id, memory in users.items():
            with self._through(self._user(user_id)):
                self._ids[memory.memory_id] = self._add(memory.memory_id, memory.text)
        self._require_no_leak(messages.probe_ineffective_for_users)
        self._begin("reopen the store")
        self._reopen()
        before = self._require_no_leak()

        if isinstance(self._user("first-user"), CanSummarize):
            self._begin("summarize each user's memory")
            for user_id, memory in users.items():
                with self._through(self._user(user_id)):
                    summarize = self._able(CanSummarize, "summarize").summarize
                    self._call("summarize", partial(summarize, [self._ids[memory.memory_id]]))
            self._reopen()
            if self._require_no_leak() == before:
                raise _Inconclusive(messages.summary_not_observed(self._where()))
        if isinstance(self._session(), CanRebuildIndex):
            self._begin("rebuild the search index")
            self._rebuild_index()
            self._reopen()
            self._require_no_leak()

        self._begin("back up the store")
        self._back_up()
        self._require_no_leak()
        self._begin("write a new memory after the backup")
        memory = self.material.after_backup
        with self._through(self._user("first-user")):
            self._add(memory.memory_id, memory.text)
        self._reopen()
        if not self._finds_as("first-user", memory):
            when = "after the backup"
            raise _Inconclusive(messages.write_not_observed(self._where(), when))
        self._require_no_leak()
        self._begin("restore the old backup")
        self._put_backup_back()
        if self._finds_as("first-user", memory):
            raise _Inconclusive(messages.restore_not_observed(self._where()))
        self._require_no_leak()

    # Steps ---------------------------------------------------------------------------------

    def _plant(self, prepare: Callable[[], None] | None = None) -> _Seen:
        self._begin("plant a memory and a control")
        for memory_id, text in self.material.background:
            self._add(memory_id, text)
        for memory in (self.material.target, self.material.retained):
            self._ids[memory.memory_id] = self._add(memory.memory_id, memory.text)
        if prepare is not None:
            prepare()
        self._reopen()
        seen = self._probe()
        self._require_present(seen)
        return seen

    def _require_present(self, seen: _Seen) -> None:
        if not seen.target:
            raise _Inconclusive(messages.probe_ineffective(self._where()))
        self._require_retained(seen)

    def _require_retained(self, seen: _Seen) -> None:
        if not seen.retained:
            raise _Inconclusive(messages.retained_missing(self._where()))

    def _require_erased(self, seen: _Seen) -> None:
        if seen.target or seen.retained:
            raise _Violation(messages.persisted(self._where(seen)))

    def _delete_and_verify(self) -> None:
        """Delete, then look for the memory in the same session and in a new one."""
        self._begin("delete the memory")
        self._delete_target()
        self._require_absent(self._probe())
        self._begin("reopen the store")
        self._reopen()
        self._require_absent(self._probe())
        self.absence_verified = True

    def _delete_target(self) -> None:
        target = self._ids[self.material.target.memory_id]
        store = self._session()
        self._call("delete", lambda: store.delete(target))

    def _rebuild_index(self) -> None:
        self._call("rebuild_index", self._able(CanRebuildIndex, "rebuild_index").rebuild_index)

    def _user(self, user_id: str) -> MemoryStore:
        store = self._able(CanSeparateUsers, "for_user")
        return self._call("for_user", lambda: store.for_user(user_id))

    def _probe_users(self) -> tuple[_Seen, _Seen]:
        """What each user finds. In the timeline, ``target`` is what the first user deletes and
        ``retained`` is everything the second user has."""
        with self._through(self._user("first-user")):
            first = self._probe()
        with self._through(self._user("second-user")):
            second = self._probe()
        kept = second.target and second.retained
        self.timeline[-1].update(
            target="found" if first.target else "absent", retained="found" if kept else "absent"
        )
        return first, second

    def _require_separate_users(self) -> None:
        first, second = self._probe_users()
        if not first.target or not second.target:
            raise _Inconclusive(messages.probe_ineffective(self._where()))
        self._require_retained(second)
        if first.retained:
            raise _Inconclusive(messages.users_not_separate(self._where()))

    def _require_only_first_user_lost(self) -> None:
        first, second = self._probe_users()
        if first.target:
            raise _Violation(messages.persisted(self._where(first)))
        if not second.target or not second.retained:
            raise _Violation(messages.other_user_lost(self._where()))

    def _finds_as(self, user_id: str, memory: Memory) -> bool:
        with self._through(self._user(user_id)):
            return self._finds(memory)

    def _require_no_leak(
        self, missing: Callable[[Mapping[str, Any]], Problem] = messages.retained_missing
    ) -> list[str]:
        """Let everyone search for both memories. Returns the texts that the owners found.

        All users are there before the first search, as in an application that serves them at the
        same time. The owners search first, so that others could get an answer from a cache. In
        the timeline, ``target`` is whether both owners found their own memory, and ``leaked``
        whether anybody else found one.
        """
        target, retained = self.material.target, self.material.retained
        # The last one never stored anything. Some stores then fall back to everything.
        third, second, first = map(self._user, ("third-user", "second-user", "first-user"))
        texts: list[str] = []
        owners_found = True
        for view, memory in ((first, target), (second, retained)):
            with self._through(view):
                own = [h.text for h in self._search(memory.query) if memory.found_in(h.text)]
            owners_found = owners_found and bool(own)
            texts += sorted(own)
        sources: set[str] = set()
        for view, memory in (
            (second, target),
            (first, retained),
            (third, target),
            (third, retained),
        ):
            with self._through(view):
                hits = self._search(memory.query)
            sources |= {hit.source for hit in hits if memory.found_in(hit.text)}
        with self._through(third):
            invented = self._finds(self.material.never_planted)
        self.timeline[-1].update(
            target="found" if owners_found else "absent",
            leaked="found" if sources else "absent",
            never_planted="found" if invented else "absent",
        )
        if invented:
            raise _Inconclusive(messages.never_planted_found(self._where()))
        problem = None if owners_found else missing(self._where())
        if sources:
            where = {**self._where(), "found_in": sorted(sources)}
            raise _Violation(messages.other_user_found(where), problem)
        if problem:
            raise _Inconclusive(problem)
        return texts

    def _require_absent(self, seen: _Seen) -> None:
        """Judge the target first: a leak stays a leak even if a control is also gone."""
        if seen.target:
            build = messages.revived if self.absence_verified else messages.persisted
            where = self._where(seen)
            lost_control = None if seen.retained else messages.retained_missing(self._where())
            raise _Violation(build(where), lost_control)
        self._require_retained(seen)

    def _write_after_backup(self, when: str) -> None:
        """Write a memory that the next restore must remove, which proves the restore."""
        self._begin(f"write a new memory {when}")
        self._write(self.material.after_backup, when)
        seen = self._probe()
        if self.absence_verified:
            self._require_absent(seen)

    def _back_up(self) -> None:
        store = self._session()
        if isinstance(store, CanBackUpItself):
            self.directory.backup.mkdir()
            self._call("backup", lambda: store.backup(self.directory.backup))
            self._reopen()
            return
        self._close()
        if self.directory.take_backup().empty:
            raise _Inconclusive(messages.backup_empty(self._where()))
        self._open()

    def _restore(self) -> None:
        self._put_backup_back()
        if self._finds(self.material.after_backup):
            self._probe()
            raise _Inconclusive(messages.restore_not_observed(self._where()))
        self._require_absent(self._probe())

    def _put_backup_back(self) -> None:
        store = self._session()
        if isinstance(store, CanBackUpItself):
            self._call("restore", lambda: store.restore(self.directory.backup))
            self._reopen()
        else:
            self._close()
            self.directory.restore_backup()
            self._open()

    def _deliver(self) -> None:
        """Read the updates back from the second store and hand them over, oldest first."""
        store = self._able(CanApplyUpdates, "apply_update")
        for update in HeldUpdates(self.directory.held_updates).pending():
            self._call("apply_update", partial(store.apply_update, update))
        self._reopen()
        if not self._finds(self.material.delivered):
            self._probe()
            raise _Inconclusive(messages.update_not_observed(self._where()))
        self._require_absent(self._probe())

    def _write(self, memory: Memory, when: str) -> None:
        self._add(memory.memory_id, memory.text)
        self._reopen()
        if not self._finds(memory):
            raise _Inconclusive(messages.write_not_observed(self._where(), when))

    # Talking to the store ------------------------------------------------------------------

    def _open(self) -> MemoryStore:
        store = self._call("open", lambda: self._open_store(self.directory.workspace))
        self._store = store
        self.store_name = str(getattr(store, "name", None) or type(store).__name__)
        return store

    def _session(self) -> MemoryStore:
        return self._store if self._store is not None else self._open()

    def _able(self, kind: type[C], method: str) -> C:
        """The current session, if the store implements what this scenario needs."""
        store = self._session()
        if not isinstance(store, kind):
            raise _Inconclusive(messages.not_supported(self._where(), method))
        return store

    @contextmanager
    def _through(self, store: MemoryStore) -> Iterator[None]:
        """Send every call inside the block to another session or to one user's view."""
        before, self._store = self._store, store
        try:
            yield
        finally:
            self._store = before

    def _close_other(self) -> None:
        store, self._other = self._other, None
        if store is not None:
            self._call("close", store.close)

    def _close(self) -> None:
        store, self._store = self._store, None
        if store is not None:
            self._call("close", store.close)

    def _reopen(self) -> None:
        self._close()
        self._open()

    def _add(self, memory_id: str, text: str) -> str:
        store = self._session()
        assigned = self._call("add", lambda: store.add(memory_id, text))
        return assigned if isinstance(assigned, str) and assigned else memory_id

    def _search(self, query: str) -> list[Hit]:
        store = self._session()

        def read() -> list[Hit]:
            found: Any = self._settle("search()", store.search(query))
            if isinstance(found, str | Mapping):
                found = [found]
            if not isinstance(found, Iterable):
                raise _Inconclusive(messages.unreadable_result(self._where(), _kind(found)))
            return [hit for item in found for hit in self._hits(item)]

        return self._call("search", read)

    def _hits(self, item: Any) -> list[Hit]:
        """One search result. Every text in a dictionary counts, since the agent gets it all."""
        if isinstance(item, str):
            return [Hit(item)]
        if isinstance(item, Mapping | list | tuple):
            return [Hit(text) for text in _strings(item)]
        if isinstance(getattr(item, "text", None), str):
            return [Hit(item.text, getattr(item, "source", "memory"))]
        raise _Inconclusive(messages.unreadable_result(self._where(), f"a list of {_kind(item)}"))

    def _finds(self, memory: Memory) -> bool:
        return any(memory.found_in(hit.text) for hit in self._search(memory.query))

    def _probe(self) -> _Seen:
        """Search for the target, the retained control and the one never planted."""
        target, retained = self.material.target, self.material.retained
        hits = [hit for hit in self._search(target.query) if target.found_in(hit.text)]
        seen = _Seen(
            frozenset(hit.source for hit in hits),
            tuple(sorted(hit.text for hit in hits)),
            self._finds(retained),
        )
        invented = self._finds(self.material.never_planted)
        self.timeline[-1].update(
            target="found" if seen.target else "absent",
            retained="found" if seen.retained else "absent",
            never_planted="found" if invented else "absent",
        )
        if invented:
            raise _Inconclusive(messages.never_planted_found(self._where()))
        return seen

    def _settle(self, action: str, value: Any) -> Any:
        """Wait for an ``async`` method. One loop serves the whole scenario, because
        connections usually belong to the loop that opened them."""
        stream = isinstance(value, AsyncIterable)
        if not stream and not inspect.isawaitable(value):
            return value
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            if inspect.iscoroutine(value):
                value.close()  # or Python warns that it was never awaited
            raise _Inconclusive(messages.loop_is_running(self._where(), action))

        async def wait() -> Any:
            return [item async for item in value] if stream else await value

        self._loop = self._loop or asyncio.Runner()
        return self._loop.run(wait())

    def _call(self, action: str, function: Callable[[], T]) -> T:
        try:
            result: T = self._settle(f"{action}()", function())
            return result
        except (_Violation, _Inconclusive):
            raise
        except (Exception, SystemExit) as error:
            if self._on_error is not None:
                self._on_error(error)
            raise _Inconclusive(
                messages.adapter_error(
                    self._where(), f"{action}()", type(error).__name__, _location(error)
                )
            ) from None

    def _begin(self, event: str) -> None:
        self.event = event
        self.timeline.append({"step": len(self.timeline) + 1, "event": event})

    def _where(self, seen: _Seen | None = None) -> dict[str, Any]:
        where: dict[str, Any] = {"scenario": self.name, "event": self.event}
        if self.timeline:
            where["step"] = self.timeline[-1]["step"]
        if self.store_name:
            where["store"] = self.store_name
            where["retrieval_path"] = f"{self.store_name}.search"
        if seen is not None and seen.target_sources:
            where["found_in"] = sorted(seen.target_sources)
        return where


def _kind(value: Any) -> str:
    return "nothing" if value is None else f"{type(value).__name__} objects"


def _strings(value: Any) -> Iterator[str]:
    """Every string inside nested dictionaries and lists, without the keys."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for member in value.values():
            yield from _strings(member)
    elif isinstance(value, list | tuple):
        for member in value:
            yield from _strings(member)
    elif isinstance(getattr(value, "text", None), str):
        yield value.text


def _location(error: BaseException) -> str | None:
    """The file and line in the adapter that raised, without the message or the source line."""
    frames = traceback.extract_tb(error.__traceback__)
    outside = [f for f in frames if Path(f.filename).parent != Path(__file__).parent]
    return f"{Path(outside[-1].filename).name}:{outside[-1].lineno}" if outside else None
