"""Check that forgotten facts stay forgotten.

hollowtrace ghostmemory check_memory.py:open_store
"""

from __future__ import annotations

from collections.abc import Sequence

from memory_store import MemoryStore

from hollowtrace import Hit, Update, Workspace


class Adapter:
    """Translates between GhostMemory's method names and the application's own."""

    name = "sqlite memory"

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def add(self, memory_id: str, text: str) -> None:
        self.store.remember(memory_id, text)

    def delete(self, memory_id: str) -> None:
        self.store.forget(memory_id)

    def search(self, query: str) -> list[Hit]:
        return [Hit(text, origin) for origin, text in self.store.recall(query)]

    def close(self) -> None:
        self.store.close()

    # The next two are optional. Each one enables another scenario.

    def summarize(self, memory_ids: Sequence[str]) -> None:
        self.store.update_profile(list(memory_ids))

    def apply_update(self, update: Update) -> None:
        self.store.receive(update.memory_id, update.text)


def open_store(workspace: Workspace) -> Adapter:
    """Called for every new session. ``workspace`` holds two empty, disposable directories."""
    return Adapter(
        MemoryStore(
            workspace.data / "memory.sqlite",  # what your backup covers
            workspace.outside_backup / "deletions.sqlite",  # what it does not
        )
    )
