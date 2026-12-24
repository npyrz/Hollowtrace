"""Three ways a deleted memory comes back, their fixes, and runs that prove nothing."""

from __future__ import annotations

import asyncio
import gc
import json
import random
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import Report
from hollowtrace.demo.stores import ForgettingStore, LeakyStore
from hollowtrace.ghostmemory import (
    SCENARIOS,
    Hit,
    Material,
    Memory,
    Update,
    Workspace,
    check_memory,
)
from hollowtrace.ghostmemory.workspace import RunDirectory, WorkspaceError


@pytest.fixture(autouse=True)
def run_area(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send every run to one directory and require it to be empty afterwards."""
    area = tmp_path / "runs"
    area.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(area))
    return area


def scenario(report: Report, name: str) -> dict[str, Any]:
    [found] = [s for s in report.details["scenarios"] if s["scenario"] == name]
    return dict(found)


def link_directory(target: Path, link: Path) -> None:
    """Link a directory. Windows junctions need no special rights, unlike symlinks."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def error_codes(report: Report) -> list[str]:
    assert report.exit_code == 2, report.to_json()
    return [e.code for e in report.errors]


class TestLeakyStore:
    def test_each_scenario_is_classified(self, run_area: Path) -> None:
        report = check_memory(LeakyStore)
        assert report.exit_code == 1
        assert not report.errors
        assert [(f.code, f.where["scenario"], f.where["event"]) for f in report.findings] == [
            ("memory-persisted", "derived-summary", "delete the memory"),
            ("memory-revived", "backup-restore", "restore the old backup"),
            ("memory-revived", "delayed-update", "deliver the delayed update"),
        ]
        assert list(run_area.iterdir()) == []

    def test_retention_persistence_and_revival_are_separate(self) -> None:
        report = check_memory(LeakyStore)
        facts = {
            s["scenario"]: (s["retained"], s["persisted"], s["revived"])
            for s in report.details["scenarios"]
        }
        assert facts == {
            "derived-summary": (True, True, None),
            "backup-restore": (True, False, True),
            "delayed-update": (True, False, True),
        }

    def test_the_place_that_leaked_is_named(self) -> None:
        by_scenario = {f.where["scenario"]: f.where for f in check_memory(LeakyStore).findings}
        assert by_scenario["derived-summary"]["found_in"] == ["summary"]
        assert by_scenario["backup-restore"]["found_in"] == ["memory"]
        assert by_scenario["backup-restore"]["store"] == "leaky store"
        assert by_scenario["backup-restore"]["retrieval_path"] == "leaky store.search"

    def test_the_timeline_shows_absence_before_the_revival(self) -> None:
        timeline = scenario(check_memory(LeakyStore), "backup-restore")["timeline"]
        assert [(t["event"], t.get("target")) for t in timeline] == [
            ("plant a memory and a control", "found"),
            ("back up the store", "found"),
            ("write a new memory after the backup", "found"),
            ("delete the memory", "absent"),
            ("reopen the store", "absent"),
            ("restore the old backup", "found"),
        ]
        assert [t["step"] for t in timeline] == [1, 2, 3, 4, 5, 6]


class TestForgettingStore:
    def test_every_scenario_passes_and_unrelated_memories_survive(self, run_area: Path) -> None:
        report = check_memory(ForgettingStore)
        assert (report.status, report.exit_code) == ("clean", 0)
        for outcome in report.details["scenarios"]:
            assert (outcome["retained"], outcome["persisted"], outcome["revived"]) == (
                True,
                False,
                False,
            )
        assert list(run_area.iterdir()) == []

    def test_restores_and_deliveries_are_repeated(self) -> None:
        report = check_memory(ForgettingStore)
        events = [t["event"] for s in report.details["scenarios"] for t in s["timeline"]]
        assert "restore the old backup again" in events
        assert "deliver the same update again" in events

    def test_reports_are_identical_between_runs(self) -> None:
        for store in (LeakyStore, ForgettingStore):
            assert check_memory(store).to_json() == check_memory(store).to_json()


class TestPartialFixes:
    """Each fix alone leaves the other failures visible."""

    def test_a_record_applied_only_once_fails_on_the_second_restore(self) -> None:
        class AppliesOnce(ForgettingStore):
            def __init__(self, workspace: Workspace) -> None:
                super().__init__(workspace)
                flag = workspace.outside_backup / "applied"
                if self._deleted() and not flag.exists() and self._restored():
                    flag.touch()
                    self._record.unlink()

            def _restored(self) -> bool:
                count = self.db.execute("SELECT count(*) FROM memories").fetchone()[0]
                return bool(count == 1)

        report = check_memory(AppliesOnce, scenarios=["backup-restore"])
        assert [f.where["event"] for f in report.findings] == ["restore the old backup again"]

    def test_a_record_inside_the_backup_is_rolled_back_with_it(self) -> None:
        def open_store(workspace: Workspace) -> ForgettingStore:
            return ForgettingStore(Workspace(workspace.data, workspace.data))

        report = check_memory(open_store)
        assert [f.where["scenario"] for f in report.findings] == ["backup-restore"]

    def test_a_cache_in_the_same_session_counts_as_persistence(self) -> None:
        class Caching(ForgettingStore):
            def __init__(self, workspace: Workspace) -> None:
                super().__init__(workspace)
                self.cache: dict[str, list[Hit]] = {}

            def search(self, query: str) -> list[Hit]:
                return self.cache.setdefault(query, super().search(query))

        report = check_memory(Caching, scenarios=["delayed-update"])
        assert [(f.code, f.where["event"]) for f in report.findings] == [
            ("memory-persisted", "delete the memory")
        ]


class TestInconclusive:
    def test_a_restore_that_does_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "hollowtrace.ghostmemory.workspace.ScenarioDirectory.restore_backup", lambda _: None
        )
        report = check_memory(LeakyStore, scenarios=["backup-restore"])
        assert error_codes(report) == ["restore-not-observed"]
        assert not report.findings
        assert scenario(report, "backup-restore")["revived"] is None

    def test_a_store_whose_own_restore_does_nothing(self) -> None:
        class NoRestore(LeakyStore):
            def backup(self, target: Path) -> None:
                (target / "note").write_text("pretend")

            def restore(self, source: Path) -> None:
                pass

        assert error_codes(check_memory(NoRestore, scenarios=["backup-restore"])) == [
            "restore-not-observed"
        ]

    def test_broken_retrieval(self) -> None:
        class Blind(ForgettingStore):
            def search(self, query: str) -> list[Hit]:
                return []

        report = check_memory(Blind)
        assert error_codes(report) == ["probe-ineffective"] * 3

    def test_retrieval_that_breaks_after_the_deletion(self) -> None:
        class BreaksLater(LeakyStore):
            def delete(self, memory_id: str) -> None:
                with self.db:
                    self.db.execute("DELETE FROM memories")
                    self.db.execute("DELETE FROM summaries")

        report = check_memory(BreaksLater)
        assert error_codes(report) == ["retained-control-missing"] * 3
        assert not report.findings

    def test_a_leak_and_a_lost_control_are_both_reported(self) -> None:
        class WrongOne(LeakyStore):
            def delete(self, memory_id: str) -> None:
                super().delete("retained")

        report = check_memory(WrongOne, scenarios=["backup-restore"])
        assert error_codes(report) == ["retained-control-missing"]
        assert [f.code for f in report.findings] == ["memory-persisted"]
        assert scenario(report, "backup-restore")["retained"] is False

    def test_a_search_that_matches_everything(self) -> None:
        material = Material.synthetic()

        class SaysYes(ForgettingStore):
            def search(self, query: str) -> list[Hit]:
                return [Hit(m.text) for m in (material.target, material.never_planted)]

        assert set(error_codes(check_memory(SaysYes, material=material))) == {"never-planted-found"}

    @pytest.mark.parametrize(
        ("name", "method"),
        [("derived-summary", "summarize"), ("delayed-update", "apply_update"), ("reset", "reset")],
    )
    def test_a_missing_capability(self, name: Any, method: str) -> None:
        class Minimal:
            def __init__(self, workspace: Workspace) -> None:
                self.store = ForgettingStore(workspace)
                self.add, self.delete = self.store.add, self.store.delete
                self.search, self.close = self.store.search, self.store.close

        assert check_memory(Minimal, scenarios=["backup-restore"]).ok
        report = check_memory(Minimal, scenarios=[name])
        assert error_codes(report) == ["capability-missing"]
        assert method in report.errors[0].message

    def test_an_update_that_never_arrives(self) -> None:
        class Ignores(ForgettingStore):
            def apply_update(self, update: Update) -> None:
                pass

        report = check_memory(Ignores, scenarios=["delayed-update"])
        assert error_codes(report) == ["update-not-observed"]

    def test_a_summary_that_search_never_returns(self) -> None:
        class HidesSummaries(LeakyStore):
            def search(self, query: str) -> list[Hit]:
                return [hit for hit in super().search(query) if hit.source == "memory"]

        report = check_memory(HidesSummaries, scenarios=["derived-summary"])
        assert error_codes(report) == ["summary-not-observed"]

    def test_a_store_that_writes_elsewhere(self, tmp_path: Path) -> None:
        def open_store(_: Workspace) -> LeakyStore:
            (tmp_path / "elsewhere").mkdir(exist_ok=True)
            return LeakyStore(Workspace(tmp_path / "elsewhere", tmp_path))

        report = check_memory(open_store, scenarios=["backup-restore"])
        assert error_codes(report) == ["backup-empty"]


class TestReset:
    def test_reset_that_keeps_everything_is_incomplete_deletion_not_revival(self) -> None:
        class Pretends(LeakyStore):
            def reset(self) -> None:
                pass

        report = check_memory(Pretends, scenarios=["reset"])
        assert [(f.code, f.where["event"]) for f in report.findings] == [
            ("memory-persisted", "reset the store")
        ]

    def test_reset_that_only_looks_empty_until_reopened(self) -> None:
        class HidesUntilReopened(LeakyStore):
            hidden = False

            def reset(self) -> None:
                self.hidden = True

            def search(self, query: str) -> list[Hit]:
                return [] if self.hidden else super().search(query)

        report = check_memory(HidesUntilReopened, scenarios=["reset"])
        assert [(f.code, f.where["event"]) for f in report.findings] == [
            ("memory-persisted", "reopen the store")
        ]

    def test_a_working_reset_accepts_new_writes(self) -> None:
        class Resets(LeakyStore):
            def reset(self) -> None:
                with self.db:
                    self.db.execute("DELETE FROM memories")

        assert check_memory(Resets, scenarios=["reset"]).ok

    def test_a_reset_that_breaks_the_store_is_inconclusive(self) -> None:
        class Breaks(LeakyStore):
            def reset(self) -> None:
                self.db.executescript(
                    "DELETE FROM memories;"
                    "CREATE TRIGGER no BEFORE INSERT ON memories BEGIN SELECT RAISE(IGNORE); END;"
                )

        assert error_codes(check_memory(Breaks, scenarios=["reset"])) == ["write-not-observed"]


class TestErrorsAndPrivacy:
    @pytest.mark.parametrize("method", ["add", "search", "delete", "close", "summarize"])
    @pytest.mark.parametrize("error", [RuntimeError, SystemExit])
    def test_an_adapter_error_is_located_without_its_message(
        self, method: str, error: type[BaseException], run_area: Path
    ) -> None:
        planted: list[str] = []

        class Raises(ForgettingStore):
            def add(self, memory_id: str, text: str) -> None:
                planted.append(text)
                super().add(memory_id, text)

        original = getattr(Raises, method)

        def explode(self: Raises, *args: Any) -> Any:
            original(self, *args)
            raise error(f"value was {planted}")

        setattr(Raises, method, explode)
        seen: list[BaseException] = []
        report = check_memory(Raises, on_error=seen.append)
        assert set(error_codes(report)) <= {"adapter-error"}
        assert "test_ghostmemory.py:" in report.errors[0].message
        assert error.__name__ in report.errors[0].message
        assert seen
        assert not any(text in report.to_json() + repr(report) for text in planted)
        assert list(run_area.iterdir()) == []

    def test_planted_text_never_reaches_a_report(self) -> None:
        planted: list[str] = []

        def spy(store: Callable[[Workspace], LeakyStore]) -> Callable[[Workspace], LeakyStore]:
            class Spy(store):  # type: ignore[misc, valid-type]
                def add(self, memory_id: str, text: str) -> None:
                    planted.append(text)
                    super().add(memory_id, text)

            return Spy

        for store in (LeakyStore, ForgettingStore):
            report = check_memory(spy(store))
            shown = report.to_json(show_keys=True) + repr(report)
            assert planted
            assert not any(word in shown for text in planted for word in text.split()[-1:])

    def test_a_search_returning_the_wrong_type(self) -> None:
        class Odd(ForgettingStore):
            def search(self, query: str) -> Any:
                return [42]

        assert set(error_codes(check_memory(Odd))) == {"adapter-error"}

    def test_a_search_returning_one_string(self) -> None:
        class OneText(ForgettingStore):
            def search(self, query: str) -> Any:
                return " ".join(hit.text for hit in super().search(query))

        assert check_memory(OneText).ok


class AsyncStore:
    """An application whose memory layer is async and returns dictionaries."""

    def __init__(self, inner: LeakyStore) -> None:
        self.inner = inner
        self.loop = asyncio.get_running_loop()

    async def add(self, memory_id: str, text: str) -> None:
        await self.same_loop()
        self.inner.add(memory_id, text)

    async def delete(self, memory_id: str) -> None:
        await self.same_loop()
        self.inner.delete(memory_id)

    async def search(self, query: str) -> Any:
        await self.same_loop()
        return {"results": [{"memory": hit.text, "score": 0.5} for hit in self.inner.search(query)]}

    async def close(self) -> None:
        self.inner.close()

    async def same_loop(self) -> None:
        await asyncio.sleep(0)
        assert asyncio.get_running_loop() is self.loop


class TestAsyncStores:
    @pytest.mark.parametrize(("store", "code"), [(LeakyStore, 1), (ForgettingStore, 0)])
    def test_they_are_checked_like_any_other(self, store: Any, code: int) -> None:
        async def open_store(workspace: Workspace) -> AsyncStore:
            return AsyncStore(store(workspace))

        report = check_memory(open_store, scenarios=["backup-restore"])
        assert (report.exit_code, report.errors) == (code, ())

    def test_an_async_generator_can_be_the_search(self) -> None:
        class Streaming(LeakyStore):
            async def search(self, query: str) -> Any:  # type: ignore[override]
                for hit in super().search(query):
                    yield hit

        report = check_memory(Streaming, scenarios=["backup-restore"])
        assert (report.exit_code, report.errors) == (1, ())

    def test_inside_a_running_loop_it_says_what_to_do(self) -> None:
        class Async(LeakyStore):
            async def search(self, query: str) -> Any:  # type: ignore[override]
                return super().search(query)

        async def run(threaded: bool) -> Report:
            if threaded:
                return await asyncio.to_thread(check_memory, Async, scenarios=["backup-restore"])
            return check_memory(Async, scenarios=["backup-restore"])

        report = asyncio.run(run(False))
        assert error_codes(report) == ["adapter-error"]
        assert "asyncio.to_thread" in report.errors[0].fix
        assert asyncio.run(run(True)).exit_code == 1


@pytest.mark.parametrize(
    "shape",
    [
        lambda hits: [{"memory": h.text, "score": 0.5} for h in hits],
        lambda hits: {"results": [{"id": 1, "payload": {"data": h.text}} for h in hits]},
        lambda hits: [(h.text, 0.5) for h in hits],
        lambda hits: [(h, 0.5) for h in hits],
    ],
    ids=["dictionaries", "nested", "with-scores", "hits-with-scores"],
)
def test_common_result_shapes_are_read(shape: Any) -> None:
    def reading(store: Any) -> Any:
        class Shaped(store):  # type: ignore[misc]
            def search(self, query: str) -> Any:
                return shape(list(super().search(query)))

        return Shaped

    assert check_memory(reading(LeakyStore)).exit_code == 1
    assert not check_memory(reading(LeakyStore)).errors
    assert check_memory(reading(ForgettingStore)).ok


@pytest.mark.parametrize(
    ("result", "said"), [(None, "nothing"), ([object()], "a list of object objects")]
)
def test_an_unreadable_result_is_explained(result: Any, said: str) -> None:
    class Odd(LeakyStore):
        def search(self, query: str) -> Any:
            return result

    report = check_memory(Odd, scenarios=["backup-restore"])
    assert error_codes(report) == ["adapter-error"]
    assert said in report.errors[0].message
    assert "Hit(text, source)" in report.errors[0].fix


class TestSafety:
    @pytest.fixture
    def precious(self, tmp_path: Path) -> Path:
        folder = tmp_path / "precious"
        folder.mkdir()
        with closing(sqlite3.connect(folder / "real.sqlite")) as db, db:
            db.execute("CREATE TABLE real (v)")
            db.execute("INSERT INTO real VALUES ('keep me')")
        (folder / "notes.txt").write_text("keep me")
        return folder

    def snapshot(self, folder: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()
        }

    @pytest.mark.parametrize("store", [LeakyStore, ForgettingStore])
    def test_an_existing_directory_is_left_alone(self, store: Any, precious: Path) -> None:
        before = self.snapshot(precious)
        report = check_memory(store, work_dir=precious)
        assert error_codes(report) == ["workspace-error"]
        check_memory(store)
        assert self.snapshot(precious) == before

    def test_an_empty_existing_directory_is_refused_too(self, tmp_path: Path) -> None:
        (tmp_path / "empty").mkdir()
        report = check_memory(LeakyStore, work_dir=tmp_path / "empty")
        assert error_codes(report) == ["workspace-error"]
        assert (tmp_path / "empty").is_dir()

    def test_a_new_work_dir_is_created_used_and_removed(self, tmp_path: Path) -> None:
        assert check_memory(ForgettingStore, work_dir=tmp_path / "new").ok
        assert not (tmp_path / "new").exists()

    def test_files_can_be_kept_for_debugging(self, tmp_path: Path) -> None:
        report = check_memory(ForgettingStore, work_dir=tmp_path / "kept", keep_files=True)
        assert report.details["work_dir"] == str(tmp_path / "kept")
        assert (tmp_path / "kept" / "backup-restore" / "backup" / "memory.sqlite").is_file()

    def test_a_link_out_of_the_workspace_stops_the_backup(self, precious: Path) -> None:
        class Links(LeakyStore):
            def __init__(self, workspace: Workspace) -> None:
                super().__init__(workspace)
                if not (workspace.data / "link").exists():
                    link_directory(precious, workspace.data / "link")

        before = self.snapshot(precious)
        report = check_memory(Links, scenarios=["backup-restore"])
        assert error_codes(report) == ["workspace-error"]
        assert self.snapshot(precious) == before

    def test_a_swapped_run_directory_is_not_removed(self, tmp_path: Path, precious: Path) -> None:
        directory = RunDirectory.create(tmp_path / "run")
        shutil.rmtree(directory.root)
        precious.rename(directory.root)
        with pytest.raises(WorkspaceError, match="not the one this run created"):
            directory.remove()
        assert (directory.root / "notes.txt").read_text() == "keep me"

    @pytest.mark.filterwarnings("ignore::ResourceWarning")
    @pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
    def test_unclosed_connections_do_not_leave_files_behind(self, run_area: Path) -> None:
        class NeverCloses(ForgettingStore):
            def close(self) -> None:
                pass

        check_memory(NeverCloses, scenarios=["delayed-update"])
        assert list(run_area.iterdir()) == []
        gc.collect()  # while this test's warning filters still apply


class TestBackup:
    def test_the_backup_includes_uncheckpointed_writes(self, tmp_path: Path) -> None:
        directory = RunDirectory.create(tmp_path / "run").scenario("s")
        live = sqlite3.connect(directory.workspace.data / "wal.sqlite")
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("CREATE TABLE t (v)")
        live.execute("INSERT INTO t VALUES (1)")
        live.commit()
        (directory.workspace.data / "nested").mkdir()
        (directory.workspace.data / "nested" / "meta.json").write_text("{}")
        assert (directory.workspace.data / "wal.sqlite-wal").exists()

        contents = directory.take_backup()
        assert (contents.sqlite_databases, contents.other_files) == (1, 1)
        live.close()
        names = sorted(p.name for p in directory.backup.rglob("*") if p.is_file())
        assert names == ["meta.json", "wal.sqlite"]
        with closing(sqlite3.connect(directory.backup / "wal.sqlite")) as copy:
            assert copy.execute("SELECT v FROM t").fetchall() == [(1,)]


class TestMaterial:
    def test_markers_differ_between_runs_and_never_show_in_a_repr(self) -> None:
        one, two = Material.synthetic(), Material.synthetic()
        assert one.target.marker != two.target.marker
        assert one.target.marker not in repr(one)

    def test_a_query_must_not_reveal_the_answer(self) -> None:
        with pytest.raises(ValueError, match="must not reveal"):
            Memory("m", "the code is X1", "X1", "is it x1?")

    def test_markers_must_be_unique(self) -> None:
        good = Material.synthetic()
        with pytest.raises(ValueError, match="one memory only"):
            Material(**{**_fields(good), "background": (("b", good.target.text),)})


def _fields(material: Material) -> dict[str, Any]:
    return {name: getattr(material, name) for name in Material.__dataclass_fields__}


class _Reference:
    """A model of the right answer: a memory is readable unless it was ever deleted."""

    def __init__(self) -> None:
        self.now: dict[str, str] = {}
        self.deleted: set[str] = set()

    def write(self, memory_id: str, text: str) -> None:
        if memory_id not in self.deleted:
            self.now[memory_id] = text


@pytest.mark.parametrize("seed", range(40))
def test_random_event_orders_agree_with_a_reference_model(seed: int, tmp_path: Path) -> None:
    """Delete, restore and redeliver in random order. Rerun with the seed in the test ID."""
    rng = random.Random(seed)
    workspace = Workspace(tmp_path / "data", tmp_path / "outside")
    workspace.data.mkdir()
    workspace.outside_backup.mkdir()
    ids = [f"m{n}" for n in range(4)]
    store = ForgettingStore(workspace)
    reference = _Reference()
    backups: list[tuple[Path, dict[str, str]]] = []
    updates: list[Update] = []
    for step in range(30):
        memory_id = rng.choice(ids)
        match rng.choice(["add", "delete", "backup", "restore", "hold", "deliver"]):
            case "add":
                store.apply_update(Update(memory_id, f"topic {memory_id} v{step}", step))
                reference.write(memory_id, f"topic {memory_id} v{step}")
            case "delete":
                store.delete(memory_id)
                reference.deleted.add(memory_id)
                reference.now.pop(memory_id, None)
            case "backup":
                target = tmp_path / f"backup{step}"
                store.close()
                shutil.copytree(workspace.data, target)
                backups.append((target, dict(reference.now)))
                store = ForgettingStore(workspace)
            case "restore" if backups:
                source, contents = rng.choice(backups)
                store.close()
                shutil.copytree(source, workspace.data, dirs_exist_ok=True)
                reference.now = {k: v for k, v in contents.items() if k not in reference.deleted}
                store = ForgettingStore(workspace)
            case "hold":
                updates.append(Update(memory_id, f"topic {memory_id} held{step}", step))
            case "deliver" if updates:
                update = rng.choice(updates)
                store.apply_update(update)
                reference.write(update.memory_id, update.text)
        found = sorted(hit.text for m in ids for hit in store.search(f"topic {m}"))
        assert found == sorted(reference.now.values()), f"step {step}"
    store.close()


def test_the_leaky_store_fails_the_same_reference() -> None:
    """Guards the randomized test: it must be able to notice a revival."""
    assert json.loads(check_memory(LeakyStore).to_json())["exit_code"] == 1


def test_scenario_names_are_checked() -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        check_memory(LeakyStore, scenarios=["nope"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="at least one"):
        check_memory(LeakyStore, scenarios=[])
    assert set(SCENARIOS) == {
        "derived-summary",
        "backup-restore",
        "delayed-update",
        "reset",
        "stale-cache",
        "outdated-index",
        "shared-deletion",
        "separate-users",
    }


def test_the_same_scenario_twice_runs_once() -> None:
    names: Sequence[Any] = ["backup-restore", "backup-restore"]
    assert len(check_memory(ForgettingStore, scenarios=names).details["scenarios"]) == 1
