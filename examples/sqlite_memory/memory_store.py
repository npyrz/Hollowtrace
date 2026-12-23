"""An agent's memory in SQLite. It does not know that Hollowtrace exists.

Deletions are written to a second database that backups of the first one do not contain. They
are applied on every start and checked before every incoming update.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


class MemoryStore:
    """Remembers facts, keeps a short profile built from them, and forgets on request."""

    def __init__(self, database: Path, deletions: Path) -> None:
        self.db = sqlite3.connect(database)
        self.deletions = sqlite3.connect(deletions)
        self.db.execute("CREATE TABLE IF NOT EXISTS facts (id TEXT PRIMARY KEY, text TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS profile (fact_id TEXT, line TEXT)")
        self.deletions.execute("CREATE TABLE IF NOT EXISTS deleted (id TEXT PRIMARY KEY)")
        self._apply_deletions()

    def remember(self, fact_id: str, text: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO facts VALUES (?, ?)", (fact_id, text))

    def update_profile(self, fact_ids: list[str]) -> None:
        """Derive one profile line per fact and note which fact it came from."""
        with self.db:
            for fact_id in fact_ids:
                self.db.execute(
                    "INSERT INTO profile SELECT id, 'Known: ' || text FROM facts WHERE id = ?",
                    (fact_id,),
                )

    def forget(self, fact_id: str) -> None:
        with self.deletions:
            self.deletions.execute("INSERT OR IGNORE INTO deleted VALUES (?)", (fact_id,))
        self._apply_deletions()

    def receive(self, fact_id: str, text: str) -> None:
        """Accept a fact from another device, however late it arrives."""
        if fact_id not in self._deleted():
            self.remember(fact_id, text)

    def recall(self, query: str) -> list[tuple[str, str]]:
        """What the agent reads: ``(origin, text)`` for every match."""
        rows = self.db.execute(
            "SELECT 'fact', text FROM facts WHERE text LIKE :q "
            "UNION ALL SELECT 'profile', line FROM profile WHERE line LIKE :q",
            {"q": f"%{query}%"},
        )
        return list(rows)

    def close(self) -> None:
        self.db.close()
        self.deletions.close()

    def _deleted(self) -> set[str]:
        return {fact_id for (fact_id,) in self.deletions.execute("SELECT id FROM deleted")}

    def _apply_deletions(self) -> None:
        with self.db:
            for fact_id in self._deleted():
                self.db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
                self.db.execute("DELETE FROM profile WHERE fact_id = ?", (fact_id,))
