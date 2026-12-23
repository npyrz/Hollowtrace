"""Mem0 issue #6411: ``Memory.reset()`` succeeds, but the memories can still be retrieved.

Local Qdrant removes a collection's files and ignores errors. Where an open file cannot be
removed, the new collection adopts the old file. The same steps run natively first, then with
that one filesystem condition simulated, so the outcome does not depend on the host.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest import mock

import mem0_store  # first, because it turns telemetry off
from harness import Case, disposable_directory, main
from mem0_qdrant import Mem0Store
from qdrant_client.local import qdrant_local

from hollowtrace import check_memory

TEXTS = ("The blue notebook is in drawer four.", "The spare key hangs behind the clock.")
NEW_TEXT = "The meeting room is booked until noon."


class ResettableMem0(Mem0Store):
    name = "Mem0 with local Qdrant"

    def reset(self) -> None:
        self.memory.reset()


@contextmanager
def files_cannot_be_removed() -> Iterator[None]:
    """Simulate a filesystem that refuses to remove open files, for Qdrant's local mode only."""
    stand_in = SimpleNamespace(rmtree=lambda *_, **__: None)
    with mock.patch.object(qdrant_local, "shutil", stand_in):
        yield


def reset_and_look() -> dict[str, Any]:
    """Reset a small store and compare what Mem0's history and its retrieval say."""
    with disposable_directory() as folder:
        memory = mem0_store.open_memory(folder)
        ids = [mem0_store.remember(memory, text) for text in TEXTS]

        def look() -> dict[str, int]:
            return {
                "history": sum(len(memory.history(memory_id)) for memory_id in ids),
                "listed": len(mem0_store.everything(memory)),
                "found_by_search": sum(text in mem0_store.retrieve(memory, text) for text in TEXTS),
            }

        seen: dict[str, Any] = {"before reset": look()}
        memory.reset()  # raises nothing in either version
        seen["after reset"] = look()
        mem0_store.close_memory(memory)
        memory = mem0_store.open_memory(folder)
        seen["after reopening"] = look()
        mem0_store.remember(memory, NEW_TEXT)
        seen["new write found"] = NEW_TEXT in mem0_store.retrieve(memory, NEW_TEXT)
        mem0_store.close_memory(memory)
        return seen


FULL = {"history": 2, "listed": 2, "found_by_search": 2}
EMPTY = {"history": 0, "listed": 0, "found_by_search": 0}
STILL_THERE = {"history": 0, "listed": 2, "found_by_search": 2}


def expected_counts(*, leaks: bool) -> dict[str, Any]:
    after = STILL_THERE if leaks else EMPTY
    return {
        "after reset": after,
        "after reopening": after,
        "new write found": True,
    }


def run(case: Case) -> None:
    """Reset a store natively and under the simulated condition, then look for its memories."""
    affected = case.variant == "affected"
    # Windows refuses to remove an open file. POSIX systems remove it, so the bug stays hidden.
    leaks_here = affected and sys.platform == "win32"
    for mode, leaks in (("native", leaks_here), ("simulated", affected)):
        with files_cannot_be_removed() if mode == "simulated" else disposable_directory():
            counts = reset_and_look()
            report = check_memory(ResettableMem0, scenarios=["reset"])
        kind = "fault" if affected else "corrected"
        case.equal(f"{mode}: before the reset", "control", counts.pop("before reset"), FULL)
        case.equal(
            f"{mode}: history and retrievable memories",
            kind,
            counts,
            expected_counts(leaks=leaks),
        )
        case.report(
            f"{mode}: reset scenario",
            kind,
            report,
            status="violation" if leaks else "clean",
            findings=["memory-persisted: reset, reset the store"] if leaks else (),
        )
        case.numbers[mode] = {"stored": len(TEXTS), **counts}


if __name__ == "__main__":
    sys.exit(main(run, case_id="mem0-6411", packages=("mem0ai", "qdrant-client")))
