"""The public validation cases, replayed offline from frozen fixtures.

``python scripts/check.py --full`` runs the same case files against the real upstream projects.
Here the simulators, FastMCP and Mem0 are replaced by recordings and small stand-ins, so these
tests guard Hollowtrace and say nothing new about those projects.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from hollowtrace import Workspace, check_memory

pytest.importorskip("openai", reason="the validation cases need the dev extra")

import bfcl
import chicago_311
import fastmcp_3717
import longmemeval_v2
import prepare
import tau2_bench
from harness import FIXTURES, Case, outcome


@pytest.mark.parametrize(
    "run",
    [chicago_311.run, tau2_bench.run, bfcl.run, longmemeval_v2.run],
    ids=["chicago-311", "tau2-bench", "bfcl", "longmemeval-v2"],
)
def test_case_from_its_frozen_fixture(run: Callable[[Case], None]) -> None:
    case = Case("frozen")
    run(case)
    case.require()


@pytest.mark.parametrize("variant", ["affected", "patched"])
def test_fastmcp_recording(variant: str) -> None:
    case = Case("fastmcp-3717", variant=variant)
    fastmcp_3717.run(case)
    case.require()


class StandInStore:
    """A simulation of Mem0 issue #6411: one collection in one file, reset by removing it.

    ``locked`` stands for a filesystem that refuses to remove an open file. ``patched`` deletes
    the records that survive, which is what Mem0 2.0.13 does.
    """

    name = "stand-in for Mem0 with local Qdrant"
    locked = True
    patched = False

    def __init__(self, workspace: Workspace) -> None:
        self.file = workspace.data / "collection.sqlite"
        self._open()

    def _open(self) -> None:
        self.db = sqlite3.connect(self.file)
        self.db.execute("CREATE TABLE IF NOT EXISTS points (id TEXT PRIMARY KEY, text TEXT)")

    def add(self, memory_id: str, text: str) -> None:
        with self.db:
            self.db.execute("INSERT INTO points VALUES (?, ?)", (memory_id, text))

    def delete(self, memory_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM points WHERE id = ?", (memory_id,))

    def search(self, query: str) -> list[str]:
        rows = self.db.execute("SELECT text FROM points WHERE text LIKE ?", (f"%{query}%",))
        return [text for (text,) in rows]

    def reset(self) -> None:
        self.db.close()
        if not self.locked:
            self.file.unlink()
        self._open()  # adopts whatever file is still there
        if self.patched:
            with self.db:
                self.db.execute("DELETE FROM points")

    def close(self) -> None:
        self.db.close()


@pytest.mark.parametrize(
    ("locked", "patched", "findings"),
    [
        (True, False, ["memory-persisted: reset, reset the store"]),
        (True, True, []),
        (False, False, []),
    ],
    ids=["affected", "patched", "affected-but-files-can-be-removed"],
)
def test_reset_that_leaves_the_file_behind(
    locked: bool, patched: bool, findings: list[str]
) -> None:
    store = type("Store", (StandInStore,), {"locked": locked, "patched": patched})
    observed = outcome(check_memory(store, scenarios=["reset"]))
    status = "violation" if findings else "clean"
    assert observed == {"status": status, "findings": findings, "errors": []}


def test_stale_backup_revives_a_memory_in_the_stand_in() -> None:
    observed = outcome(check_memory(StandInStore, scenarios=["backup-restore"]))
    assert observed["findings"] == ["memory-revived: backup-restore, restore the old backup"]


def test_every_source_is_pinned() -> None:
    manifest = prepare.manifest()
    for name, source in manifest["sources"].items():
        assert source["repository"].startswith("https://"), name
        assert source["license"], name
        if "files" in source:
            assert len(source["revision"]) == 40, name
            assert "{revision}" in source["download"], name
            assert all(len(digest) == 64 for digest in source["files"].values()), name
    for name, environment in manifest["environments"].items():
        lock = prepare.HERE / "requirements" / environment["requirements"]
        pins = [line for line in lock.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
        assert pins, name
        assert all("==" in pin for pin in [*pins, *environment.get("packages", [])]), name


def test_frozen_files_are_the_reviewed_ones() -> None:
    expected = prepare.manifest()["fixtures"]
    present = {path.name for path in Path(FIXTURES).glob("*.json")}
    assert present == set(expected)
    for name, digest in expected.items():
        assert prepare.sha256((FIXTURES / name).read_bytes()) == digest, name


def test_chicago_rows_hold_nothing_but_type_and_status() -> None:
    frozen = chicago_311.fixture("chicago_311.json")
    assert len(frozen["rows"]) == 100
    assert all(len(row) == 2 for row in frozen["rows"])
    assert {status for _, status in frozen["rows"]} == {"Completed", "Open", "Canceled"}
    assert "www.cityofchicago.org" in frozen["disclaimer"]
