"""Check that memories deleted from Chroma stay deleted.

hollowtrace ghostmemory check_memory.py:open_store --scenario backup-restore --scenario delayed-update
"""  # noqa: E501

from __future__ import annotations

import re
import zlib

from memory_store import MemoryStore

from hollowtrace import Update, Workspace


def embed(text: str) -> list[float]:
    """Counts words into 256 buckets. Needs no model and no download, and never changes."""
    vector = [0.0] * 256
    for word in re.findall(r"\w+", text.casefold()):
        vector[zlib.crc32(word.encode()) % 256] += 1.0
    return vector


class Adapter:
    """Translates between GhostMemory's method names and the application's own."""

    name = "Chroma"

    def __init__(self, store: MemoryStore) -> None:
        self.add = store.remember
        self.delete = store.forget
        self.search = store.recall
        self.close = store.close
        self.store = store

    def apply_update(self, update: Update) -> None:
        self.store.receive(update.memory_id, update.text)


def open_store(workspace: Workspace) -> Adapter:
    deletions = workspace.outside_backup / "deletions.sqlite"
    return Adapter(MemoryStore(workspace.data / "chroma", deletions, embed))
