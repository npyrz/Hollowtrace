"""The small interface between GhostMemory and your memory store."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeAlias, runtime_checkable


@dataclass(frozen=True, slots=True)
class Workspace:
    """Two fresh directories that belong to one test run.

    ``data`` is what your backup covers. GhostMemory backs it up and rolls it back.
    ``outside_backup`` is never rolled back, so deletion records belong there.
    """

    data: Path
    outside_backup: Path


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved text. ``source`` labels where it came from, such as ``"summary"``."""

    text: str = field(repr=False)
    source: str = "memory"


@dataclass(frozen=True, slots=True)
class Update:
    """A write that was made before the deletion and arrives after it.

    ``sequence`` orders events without a clock: a lower number happened earlier.
    """

    memory_id: str
    text: str = field(repr=False)
    sequence: int


class MemoryStore(Protocol):
    """What every adapter provides. ``search`` must be the path your agent really uses.

    Each method, and the function that opens the store, may also be ``async``.
    """

    def add(self, memory_id: str, text: str) -> str | None:
        """Store a memory. Return the ID to delete it by if your store assigns its own."""

    def delete(self, memory_id: str) -> None:
        """Delete a memory the way your application does."""

    def search(self, query: str) -> Iterable[str | Hit | Mapping[str, Any]]:
        """Return what the agent would see. In a dictionary, every text in it counts."""

    def close(self) -> None:
        """Release files and connections. The next session opens a new store."""


@runtime_checkable
class CanSummarize(Protocol):
    """Needed for the ``derived-summary`` scenario."""

    def summarize(self, memory_ids: Sequence[str]) -> None:
        """Write a summary derived from these memories."""


@runtime_checkable
class CanApplyUpdates(Protocol):
    """Needed for the ``delayed-update`` scenario."""

    def apply_update(self, update: Update) -> None:
        """Handle an update delivered by a queue, a replica or another device."""


@runtime_checkable
class CanReset(Protocol):
    """Needed for the ``reset`` scenario."""

    def reset(self) -> None:
        """Delete everything the way your application does."""


@runtime_checkable
class CanRebuildIndex(Protocol):
    """Needed for the ``outdated-index`` scenario."""

    def rebuild_index(self) -> None:
        """Bring the search index up to date the way your application does."""


@runtime_checkable
class CanSeparateUsers(Protocol):
    """Needed for the ``shared-deletion`` and ``separate-users`` scenarios."""

    def for_user(self, user_id: str) -> MemoryStore:
        """Return this store as one user sees it. ``delete``, and ``reset`` if there is one,
        must do what your application does for that user. Its ``close`` is never called. Several
        users are used in turns, so one call must not change what an earlier one returned."""


@runtime_checkable
class CanBackUpItself(Protocol):
    """Optional, for stores that keep data somewhere other than ``Workspace.data``."""

    def backup(self, target: Path) -> None:
        """Write a backup into this empty directory."""

    def restore(self, source: Path) -> None:
        """Replace the current contents with that backup."""


OpenStore: TypeAlias = Callable[[Workspace], MemoryStore]
