"""An agent's memory in Chroma. It does not know that Hollowtrace exists.

Deletions are written to a file that backups of the Chroma folder do not contain. They are
applied on every start and checked before every incoming update.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import chromadb
from chromadb.config import Settings

Embed = Callable[[str], list[float]]


class MemoryStore:
    def __init__(self, folder: Path, deletions: Path, embed: Embed) -> None:
        self.embed = embed
        self.client = chromadb.PersistentClient(folder, Settings(anonymized_telemetry=False))
        self.memories = self.client.get_or_create_collection("memories", embedding_function=None)
        self.deletions = sqlite3.connect(deletions)
        self.deletions.execute("CREATE TABLE IF NOT EXISTS deleted (id TEXT PRIMARY KEY)")
        self._apply_deletions()

    def remember(self, memory_id: str, text: str) -> None:
        self.memories.upsert([memory_id], documents=[text], embeddings=[self.embed(text)])

    def forget(self, memory_id: str) -> None:
        with self.deletions:
            self.deletions.execute("INSERT OR IGNORE INTO deleted VALUES (?)", (memory_id,))
        self._apply_deletions()

    def receive(self, memory_id: str, text: str) -> None:
        """Accept a memory from a queue or another device, however late it arrives."""
        if memory_id not in self._deleted():
            self.remember(memory_id, text)

    def recall(self, query: str) -> list[str]:
        """What the agent reads: the ten nearest memories."""
        found = self.memories.query([self.embed(query)], n_results=10)
        return (found["documents"] or [[]])[0]

    def close(self) -> None:
        self.client.close()
        self.deletions.close()

    def _deleted(self) -> list[str]:
        return [memory_id for (memory_id,) in self.deletions.execute("SELECT id FROM deleted")]

    def _apply_deletions(self) -> None:
        if deleted := self._deleted():
            self.memories.delete(deleted)
