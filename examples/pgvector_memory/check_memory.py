"""Check that memories deleted from Postgres stay deleted, and that users do not affect each other.

hollowtrace ghostmemory check_memory.py:open_store --scenario backup-restore --scenario shared-deletion --scenario separate-users

Needs a Postgres server for tests with pgvector, and its address in TEST_POSTGRES_URL. Every
scenario gets a schema of its own, which is dropped at the end.
"""  # noqa: E501

from __future__ import annotations

import atexit
import os
import re
import zlib
from pathlib import Path

import psycopg
from memory_store import MemoryStore
from psycopg import conninfo, sql

from hollowtrace import Workspace

URL = os.environ["TEST_POSTGRES_URL"]
SCHEMAS: set[str] = set()


def embed(text: str) -> list[float]:
    """Counts words into 256 buckets. Needs no model and no download, and never changes."""
    vector = [0.0] * 256
    for word in re.findall(r"\w+", text.casefold()):
        vector[zlib.crc32(word.encode()) % 256] += 1.0
    return vector


class Adapter:
    """GhostMemory's view of one user."""

    name = "pgvector"

    def __init__(self, store: MemoryStore, user_id: str = "someone") -> None:
        self.store = store
        self.user_id = user_id
        self.close = store.close

    def for_user(self, user_id: str) -> Adapter:
        return Adapter(self.store, user_id)

    def add(self, memory_id: str, text: str) -> None:
        self.store.remember(self.user_id, memory_id, text)

    def delete(self, memory_id: str) -> None:
        self.store.forget(self.user_id, memory_id)

    def search(self, query: str) -> list[str]:
        return self.store.recall(self.user_id, query)

    def reset(self) -> None:
        self.store.forget_user(self.user_id)

    # The data is in a server and not in the workspace, so the store makes its own backups.

    def backup(self, target: Path) -> None:
        self.store.back_up(target / "memories.copy")

    def restore(self, source: Path) -> None:
        self.store.restore(source / "memories.copy")


def open_store(workspace: Workspace) -> Adapter:
    """The same workspace always gets the same schema, so a new session finds the old data."""
    schema = f"check_{zlib.crc32(str(workspace.data).encode()):08x}"
    if schema not in SCHEMAS:
        SCHEMAS.add(schema)
        with psycopg.connect(URL) as db:
            db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    path = f"-c search_path={schema},public"
    return Adapter(MemoryStore(conninfo.make_conninfo(URL, options=path), embed))


@atexit.register
def drop_schemas() -> None:
    with psycopg.connect(URL) as db:
        for schema in SCHEMAS:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
