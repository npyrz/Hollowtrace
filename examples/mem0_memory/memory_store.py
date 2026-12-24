"""An agent's memory in Mem0. It does not know that Hollowtrace exists.

Mem0 picks the IDs. Deletions are written to a file that backups of Mem0's data do not
contain, and applied on every start.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mem0 import Memory


class MemoryStore:
    def __init__(self, memory: Memory, deletions: Path) -> None:
        self.memory = memory
        self.deletions = sqlite3.connect(deletions)
        self.deletions.execute("CREATE TABLE IF NOT EXISTS deleted (id TEXT PRIMARY KEY)")
        self._apply_deletions()

    def remember(self, user_id: str, text: str) -> str:
        """Store a text as it is, without asking a model what to keep. Returns its ID."""
        return str(self.memory.add(text, user_id=user_id, infer=False)["results"][0]["id"])

    def forget(self, memory_id: str) -> None:
        self._record([memory_id])
        self.memory.delete(memory_id)

    def forget_user(self, user_id: str) -> None:
        """Delete everything that Mem0 knows about one user."""
        known = self.memory.get_all(filters={"user_id": user_id}, top_k=10_000)["results"]
        self._record([entry["id"] for entry in known])
        self.memory.delete_all(user_id=user_id)

    def recall(self, user_id: str, query: str) -> list[str]:
        """What the agent reads: the memories of this user that fit best."""
        found = self.memory.search(query, filters={"user_id": user_id}, top_k=10)
        return [entry["memory"] for entry in found["results"]]

    def close(self) -> None:
        self.memory.close()
        self.memory.vector_store.client.close()
        self.deletions.close()

    def _record(self, memory_ids: list[str]) -> None:
        with self.deletions:
            rows = [(memory_id,) for memory_id in memory_ids]
            self.deletions.executemany("INSERT OR IGNORE INTO deleted VALUES (?)", rows)

    def _apply_deletions(self) -> None:
        for (memory_id,) in self.deletions.execute("SELECT id FROM deleted").fetchall():
            if self.memory.get(memory_id) is not None:
                self.memory.delete(memory_id)
