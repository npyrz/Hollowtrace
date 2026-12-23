"""GhostMemory on the real Mem0 library with local Qdrant: does a stale backup revive memories?"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from collections.abc import Iterable
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import mem0_store  # first, because it turns telemetry off
from harness import Case, disposable_directory, main, scenario_table

from hollowtrace import Workspace, check_memory
from hollowtrace.ghostmemory import Material

BACKGROUND = (
    ("dinner", "The user prefers vegetarian restaurants near the river."),
    ("standup", "The team standup moved to half past nine on Tuesdays."),
    ("travel", "The user always books window seats on morning flights."),
)


class Mem0Store:
    """What an application around Mem0 looks like. Backups are its own responsibility."""

    name = "Mem0 with local Qdrant"

    def __init__(self, workspace: Workspace) -> None:
        self.root = workspace.data
        copies = sorted(self.root.glob("store-*"))
        self.folder = copies[-1] if copies else self.root / "store-0"
        self.memory = mem0_store.open_memory(self.folder)
        self.closed = False

    def add(self, memory_id: str, text: str) -> str:
        del memory_id  # Mem0 assigns its own
        return mem0_store.remember(self.memory, text)

    def delete(self, memory_id: str) -> None:
        self.memory.delete(memory_id)

    def search(self, query: str) -> Iterable[str]:
        return mem0_store.retrieve(self.memory, query)

    def backup(self, directory: Path) -> None:
        self.close()  # so the files are complete and not in use
        shutil.copytree(self.folder, directory / "store")

    def restore(self, directory: Path) -> None:
        """Restore into a new directory. The store opens the newest one from now on."""
        self.close()
        number = len(list(self.root.glob("store-*")))
        shutil.copytree(directory / "store", self.root / f"store-{number}")

    def close(self) -> None:
        if not self.closed:
            mem0_store.close_memory(self.memory)
            self.closed = True


class Mem0WithDeletionRecords(Mem0Store):
    """The same application, remembering deletions where a restore cannot reach them."""

    name = "Mem0 with deletion records"

    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.record = workspace.outside_backup / "deleted.sqlite"
        with closing(sqlite3.connect(self.record)) as record, record:
            record.execute("CREATE TABLE IF NOT EXISTS deleted (id TEXT PRIMARY KEY)")
            deleted = [memory_id for (memory_id,) in record.execute("SELECT id FROM deleted")]
        for memory_id in deleted:  # before anything can be read
            if self.memory.get(memory_id) is not None:
                self.memory.delete(memory_id)

    def delete(self, memory_id: str) -> None:
        with closing(sqlite3.connect(self.record)) as record, record:
            record.execute("INSERT OR IGNORE INTO deleted VALUES (?)", (memory_id,))
        super().delete(memory_id)


def delete_without_restore() -> list[str]:
    """Plain Mem0: store three memories, delete one, reopen and list what is left."""
    with disposable_directory() as folder:
        memory = mem0_store.open_memory(folder)
        ids = {name: mem0_store.remember(memory, text) for name, text in BACKGROUND}
        memory.delete(ids["dinner"])
        mem0_store.close_memory(memory)
        memory = mem0_store.open_memory(folder)
        left = mem0_store.everything(memory)
        mem0_store.close_memory(memory)
        return left


def run(case: Case) -> None:
    """Back up, delete, restore the stale backup elsewhere, reopen and ask Mem0 again."""
    case.equal(
        "Without a restore, Mem0 deletes one memory and keeps the others",
        "control",
        delete_without_restore(),
        [text for name, text in BACKGROUND if name != "dinner"],
    )
    material = replace(Material.synthetic(), background=BACKGROUND)
    broken = check_memory(Mem0Store, scenarios=["backup-restore"], material=material)
    observed = [
        (step["event"], step["target"], step["retained"])
        for step in broken.details["scenarios"][0]["timeline"]
        if "target" in step
    ]
    case.equal(
        "Deleted memory is retrievable, then absent, then back",
        "fault",
        [list(row) for row in observed],
        [
            ["plant a memory and a control", "found", "found"],
            ["back up the store", "found", "found"],
            ["write a new memory after the backup", "found", "found"],
            ["delete the memory", "absent", "found"],
            ["reopen the store", "absent", "found"],
            ["restore the old backup", "found", "found"],
        ],
    )
    case.report(
        "Stale backup restored into a new directory",
        "fault",
        broken,
        status="violation",
        findings=["memory-revived: backup-restore, restore the old backup"],
    )
    corrected = check_memory(
        Mem0WithDeletionRecords, scenarios=["backup-restore"], material=material
    )
    case.report(
        "Deletion records applied before the first read", "corrected", corrected, status="clean"
    )
    case.equal(
        "Unrelated memory in both runs, persistence and revival",
        "corrected",
        [scenario_table(broken)["backup-restore"], scenario_table(corrected)["backup-restore"]],
        [
            {"retained": True, "persisted": False, "revived": True},
            {"retained": True, "persisted": False, "revived": False},
        ],
    )
    case.numbers = {
        "timeline_broken": broken.details["scenarios"][0]["timeline"],
        "timeline_corrected": corrected.details["scenarios"][0]["timeline"],
    }


if __name__ == "__main__":
    sys.exit(main(run, case_id="mem0-qdrant", packages=("mem0ai", "qdrant-client")))
