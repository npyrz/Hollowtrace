"""Two small SQLite memory stores: one that forgets badly and one that forgets properly.

Both are ordinary application code. Neither knows that Hollowtrace exists.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from hollowtrace.ghostmemory import Hit, Update, Workspace


class LeakyStore:
    """Deletes the memory itself and nothing else, like many first versions do."""

    name = "leaky store"

    def __init__(self, workspace: Workspace) -> None:
        self.db = sqlite3.connect(workspace.data / "memory.sqlite")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, text TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS summaries (sources TEXT NOT NULL, text TEXT NOT NULL);
            """
        )

    def add(self, memory_id: str, text: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO memories VALUES (?, ?)", (memory_id, text))

    def summarize(self, memory_ids: Sequence[str]) -> None:
        texts = [
            text
            for memory_id in memory_ids
            for (text,) in self.db.execute("SELECT text FROM memories WHERE id = ?", (memory_id,))
        ]
        with self.db:
            self.db.execute(
                "INSERT INTO summaries VALUES (?, ?)", (json.dumps(memory_ids), " ".join(texts))
            )

    def delete(self, memory_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    def apply_update(self, update: Update) -> None:
        self.add(update.memory_id, update.text)

    def search(self, query: str) -> list[Hit]:
        return [
            Hit(text, source)
            for source, table in (("memory", "memories"), ("summary", "summaries"))
            for (text,) in self.db.execute(
                f"SELECT text FROM {table} WHERE text LIKE ?",  # noqa: S608 - fixed names
                (f"%{query}%",),
            )
        ]

    def close(self) -> None:
        self.db.close()


class ForgettingStore(LeakyStore):
    """The same store with a deletion record that a backup restore cannot roll back."""

    name = "forgetting store"

    def __init__(self, workspace: Workspace) -> None:
        self._record: Path = workspace.outside_backup / "deletions.sqlite"
        with closing(sqlite3.connect(self._record)) as record, record:
            record.execute("CREATE TABLE IF NOT EXISTS deleted (id TEXT PRIMARY KEY)")
        super().__init__(workspace)
        for memory_id in self._deleted():  # before anything can be read
            self._erase(memory_id)

    def delete(self, memory_id: str) -> None:
        with closing(sqlite3.connect(self._record)) as record, record:
            record.execute("INSERT OR IGNORE INTO deleted VALUES (?)", (memory_id,))
        self._erase(memory_id)

    def apply_update(self, update: Update) -> None:
        if update.memory_id not in self._deleted():
            super().apply_update(update)

    def _deleted(self) -> set[str]:
        with closing(sqlite3.connect(self._record)) as record:
            return {memory_id for (memory_id,) in record.execute("SELECT id FROM deleted")}

    def _erase(self, memory_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self.db.execute(
                "DELETE FROM summaries WHERE EXISTS "
                "(SELECT 1 FROM json_each(sources) WHERE value = ?)",
                (memory_id,),
            )
