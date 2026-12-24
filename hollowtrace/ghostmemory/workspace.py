"""Create, back up, roll back and remove the disposable directories of one run.

Everything destructive in GhostMemory happens here, and only to directories this module
created itself.
"""

from __future__ import annotations

import gc
import secrets
import shutil
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from hollowtrace.ghostmemory.store import Update, Workspace

_SQLITE_HEADER = b"SQLite format 3\x00"
_SQLITE_SIDECARS = ("-wal", "-shm", "-journal")
_MARKER = ".hollowtrace-run"


class WorkspaceError(Exception):
    """A directory operation that was refused or failed. Messages name no contents."""


@dataclass(slots=True)
class RunDirectory:
    """The root directory of a run. It must be new, and only its creator may remove it."""

    root: Path
    token: str = field(repr=False)

    @classmethod
    def create(cls, at: Path | None = None) -> RunDirectory:
        """Create a new directory. An existing path is refused, whatever it contains."""
        if at is None:
            root = Path(tempfile.mkdtemp(prefix="hollowtrace-"))
        else:
            root = at.absolute()
            try:
                root.mkdir(parents=True)
            except FileExistsError:
                raise WorkspaceError(
                    "the work directory already exists; name a new one so nothing of yours "
                    "can be touched"
                ) from None
            except OSError as error:
                raise WorkspaceError(
                    f"the work directory cannot be created ({type(error).__name__})"
                ) from None
        token = secrets.token_hex(16)
        (root / _MARKER).write_text(token, encoding="ascii")
        return cls(root, token)

    def scenario(self, name: str) -> ScenarioDirectory:
        base = self.root / name
        directory = ScenarioDirectory(
            Workspace(base / "data", base / "outside-backup"),
            base / "backup",
            base / "held-updates.sqlite",
        )
        for path in (directory.workspace.data, directory.workspace.outside_backup):
            path.mkdir(parents=True)
        return directory

    def remove(self) -> None:
        """Delete the run directory after checking that this run created it."""
        try:
            owned = (self.root / _MARKER).read_text(encoding="ascii") == self.token
        except OSError:
            owned = False
        if not owned:
            raise WorkspaceError("the run directory is not the one this run created")
        try:
            shutil.rmtree(self.root)
        except OSError:
            # Windows cannot remove open files. Adapters that dropped their connections
            # without closing them release the files once they are collected.
            gc.collect()
            try:
                shutil.rmtree(self.root)
            except OSError as error:
                raise WorkspaceError(
                    f"the run directory could not be removed ({type(error).__name__}); "
                    "does close() release every file?"
                ) from None


@dataclass(frozen=True, slots=True)
class BackupContents:
    """What a backup covered."""

    sqlite_databases: int
    other_files: int

    @property
    def empty(self) -> bool:
        return self.sqlite_databases + self.other_files == 0


@dataclass(frozen=True, slots=True)
class ScenarioDirectory:
    """The directories of one isolated scenario."""

    workspace: Workspace
    backup: Path
    held_updates: Path

    def take_backup(self) -> BackupContents:
        """Copy the data directory. SQLite databases go through SQLite's own backup API."""
        files = self._files()
        self.backup.mkdir()
        databases = others = 0
        for source in files:
            target = self.backup / source.relative_to(self.workspace.data)
            target.parent.mkdir(parents=True, exist_ok=True)
            if _is_sqlite(source):
                with (
                    closing(sqlite3.connect(source)) as live,
                    closing(sqlite3.connect(target)) as copy,
                ):
                    live.backup(copy)
                databases += 1
            elif not _is_sidecar(source):
                shutil.copy2(source, target)
                others += 1
        return BackupContents(databases, others)

    def restore_backup(self) -> None:
        """Replace the data directory with the backup."""
        data = self.workspace.data
        self._require_own_data()
        try:
            for path in data.iterdir():
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            shutil.copytree(self.backup, data, dirs_exist_ok=True)
        except OSError as error:
            raise WorkspaceError(
                f"the backup could not be restored ({type(error).__name__}); "
                "does close() release every file?"
            ) from None

    def _require_own_data(self) -> Path:
        """The data directory, unless the store put a link to somewhere else in its place."""
        data = self.workspace.data
        found = data.resolve()
        if found != data.parent.resolve() / data.name:
            raise WorkspaceError("the store replaced its data directory with a link")
        return found

    def _files(self) -> list[Path]:
        root = self._require_own_data()
        files = []
        for path in sorted(self.workspace.data.rglob("*")):
            if not path.resolve().is_relative_to(root):
                raise WorkspaceError("the store linked to a path outside its workspace")
            if path.is_file():
                files.append(path)
        return files


def _is_sqlite(path: Path) -> bool:
    with path.open("rb") as stream:
        return stream.read(len(_SQLITE_HEADER)) == _SQLITE_HEADER


def _is_sidecar(path: Path) -> bool:
    """Whether a file belongs to a SQLite database that the backup API already covers."""
    return any(
        path.name.endswith(suffix) and _is_database(path.with_name(path.name[: -len(suffix)]))
        for suffix in _SQLITE_SIDECARS
    )


def _is_database(path: Path) -> bool:
    return path.is_file() and _is_sqlite(path)


class HeldUpdates:
    """A second persistent store that holds updates back, like a queue or an offline device."""

    def __init__(self, path: Path) -> None:
        self._path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS updates "
                "(sequence INTEGER PRIMARY KEY, memory_id TEXT NOT NULL, text TEXT NOT NULL)"
            )

    def hold(self, updates: list[Update]) -> None:
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executemany(
                "INSERT INTO updates VALUES (?, ?, ?)",
                [(u.sequence, u.memory_id, u.text) for u in updates],
            )

    def pending(self) -> list[Update]:
        """Read the held updates back from disk, oldest first."""
        with closing(sqlite3.connect(self._path)) as db:
            rows = db.execute("SELECT memory_id, text, sequence FROM updates ORDER BY sequence")
            return [Update(*row) for row in rows]
