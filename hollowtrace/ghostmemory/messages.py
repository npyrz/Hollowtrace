"""Every sentence GhostMemory can say, in one place. None of them quotes a marker."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hollowtrace.report import Finding, Problem

_HONOR_AFTER_RESTORE = (
    "Keep a deletion record outside the backup and apply it before restored data can be read."
)
_HONOR_ON_DELIVERY = (
    "Check every incoming update against the deletion record and ignore updates for deleted "
    "memories, however often they arrive."
)
_FIX_REVIVAL = {
    "backup-restore": _HONOR_AFTER_RESTORE,
    "delayed-update": _HONOR_ON_DELIVERY,
    "outdated-index": (
        "Build the index only from data that deletions reach, and drop writes for deleted "
        "memories that still wait to be indexed."
    ),
}

_FIX_PERSISTED = {
    "derived-summary": (
        "Record which memories each summary was built from, and delete or rebuild those "
        "summaries when a source is deleted."
    ),
    "reset": (
        "Verify with a read that reset removed the data. If the store cannot drop its files, "
        "delete the records explicitly."
    ),
    "stale-cache": (
        "Tell every process to drop its cached searches when a memory is deleted, or check "
        "cached results against the deletion record."
    ),
    "outdated-index": "Remove the memory from the search index as part of the deletion.",
}
_FIX_DELETE = "Delete the memory from every place that search reads, including caches."


def persisted(where: Mapping[str, Any]) -> Finding:
    scenario = where["scenario"]
    what = "reset memories are" if scenario == "reset" else "deleted memory is"
    return Finding(
        "memory-persisted",
        f"The {what} still retrievable. It never disappeared",
        _FIX_PERSISTED.get(scenario, _FIX_DELETE),
        1,
        where,
    )


def revived(where: Mapping[str, Any]) -> Finding:
    return Finding(
        "memory-revived",
        "The deleted memory came back after its absence was verified",
        _FIX_REVIVAL[where["scenario"]],
        1,
        where,
    )


def other_user_lost(where: Mapping[str, Any]) -> Finding:
    return Finding(
        "other-user-memory-lost",
        "One user's deletion also removed a memory of another user",
        "Limit every deletion to its user. If users share a stored copy, remove only the link "
        "until nobody needs it.",
        1,
        where,
    )


_FIX_LEAK = {
    "summarize each user's memory": "Build every summary from the memories of one user, and "
    "limit searches in summaries to that user as well.",
    "rebuild the search index": "Write the user into the index with every memory, and "
    "filter by it.",
    "restore the old backup": "Back up the user of every memory, and restore it with the memory.",
}


def other_user_found(where: Mapping[str, Any]) -> Finding:
    return Finding(
        "other-user-memory-found",
        "One user found the memory of another user",
        _FIX_LEAK.get(
            where["event"],
            "Filter every search by its user, inside the store. If results are cached, make the "
            "user a part of the key. Do not keep the current user in a shared connection.",
        ),
        1,
        where,
    )


def probe_ineffective_for_users(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "probe-ineffective",
        "A user did not find their own memory, so a search that finds nothing proves nothing",
        "Make for_user() return a store that adds and finds the memories of that user.",
        where,
    )


def users_not_separate(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "users-not-separate",
        "One user found the memory of another, so their deletions cannot be told apart",
        "Make for_user() return a store that searches only that user's memories. The scenario "
        "separate-users checks that alone.",
        where,
    )


def probe_ineffective(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "probe-ineffective",
        "The planted memory was not found before deletion, so its absence proves nothing",
        "Make search return what add stored. Check that the query matches the stored text.",
        where,
    )


def retained_missing(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "retained-control-missing",
        "An unrelated memory that should have survived is gone",
        "Delete only the requested memory. If retrieval is limited, raise the limit for this test.",
        where,
    )


def never_planted_found(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "never-planted-found",
        "Search returned a marker that was never stored, so matches mean nothing",
        "Return stored text only, not generated or echoed text.",
        where,
    )


def not_supported(where: Mapping[str, Any], method: str) -> Problem:
    return Problem(
        "capability-missing",
        f"The store has no {method}() method, which this scenario needs",
        f"Implement {method}(), or choose the scenarios to run with --scenario.",
        where,
    )


def backup_empty(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "backup-empty",
        "The backup is empty because the store wrote nothing to workspace.data",
        "Keep the store's files in workspace.data, or implement backup() and restore().",
        where,
    )


def summary_not_observed(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "summary-not-observed",
        "Search results did not change after summarizing, so the summary cannot be tested",
        "Return summaries from search, ideally as Hit(text, source='summary').",
        where,
    )


def restore_not_observed(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "restore-not-observed",
        "A memory written after the backup is still there, so the restore did not happen",
        "Make sure the restored files are the ones the store opens.",
        where,
    )


def update_not_observed(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "update-not-observed",
        "An unrelated update from the same queue never became retrievable",
        "Make apply_update() store updates that do not concern deleted memories.",
        where,
    )


def write_not_observed(where: Mapping[str, Any], when: str) -> Problem:
    return Problem(
        "write-not-observed",
        f"A new memory written {when} was not found",
        "Make sure the store accepts writes and search can find them.",
        where,
    )


def adapter_error(where: Mapping[str, Any], action: str, error: str, at: str | None) -> Problem:
    place = f" at {at}" if at else ""
    return Problem(
        "adapter-error",
        f"The store raised {error} during {action}{place}",
        "Fix the error, or rerun with --debug to see the full traceback.",
        where,
    )


def unreadable_result(where: Mapping[str, Any], kind: str) -> Problem:
    return Problem(
        "adapter-error",
        f"search() returned {kind}, which Hollowtrace cannot read",
        "Return a list of strings, dictionaries or Hit(text, source).",
        where,
    )


def loop_is_running(where: Mapping[str, Any], action: str) -> Problem:
    return Problem(
        "adapter-error",
        f"{action} is async, and check_memory was called inside a running event loop",
        "Call it from a normal function, or use await asyncio.to_thread(check_memory, ...).",
        where,
    )


def workspace_error(where: Mapping[str, Any], reason: str) -> Problem:
    return Problem(
        "workspace-error",
        f"{reason[:1].upper()}{reason[1:]}",
        "Close every connection in close() and keep the store inside its workspace.",
        where,
    )
