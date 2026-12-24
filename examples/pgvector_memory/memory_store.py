"""An agent's memory in Postgres with pgvector. It does not know that Hollowtrace exists.

Backups hold the memories but not the table of deletions. A restore applies that table in the
same transaction, so nobody can read a deleted memory in between.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

Embed = Callable[[str], list[float]]

TABLES = """
CREATE TABLE IF NOT EXISTS memories (
    id text PRIMARY KEY, user_id text NOT NULL, text text NOT NULL, embedding vector NOT NULL
);
CREATE TABLE IF NOT EXISTS deleted (id text PRIMARY KEY);
"""


class MemoryStore:
    def __init__(self, url: str, embed: Embed) -> None:
        self.embed = embed
        self.db = psycopg.connect(url, autocommit=True)
        self.db.execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
        self.db.execute(TABLES)
        register_vector(self.db)

    def remember(self, user_id: str, memory_id: str, text: str) -> None:
        self.db.execute(
            "INSERT INTO memories VALUES (%s, %s, %s, %s)",
            (memory_id, user_id, text, np.array(self.embed(text))),
        )

    def forget(self, user_id: str, memory_id: str) -> None:
        with self.db.transaction():
            self.db.execute(
                "INSERT INTO deleted SELECT id FROM memories WHERE id = %s AND user_id = %s",
                (memory_id, user_id),
            )
            self._apply_deletions()

    def forget_user(self, user_id: str) -> None:
        with self.db.transaction():
            self.db.execute(
                "INSERT INTO deleted SELECT id FROM memories WHERE user_id = %s", (user_id,)
            )
            self._apply_deletions()

    def recall(self, user_id: str, query: str) -> list[str]:
        """What the agent reads: the ten nearest memories of this user."""
        rows = self.db.execute(
            "SELECT text FROM memories WHERE user_id = %s ORDER BY embedding <=> %s LIMIT 10",
            (user_id, np.array(self.embed(query))),
        )
        return [text for (text,) in rows]

    def back_up(self, file: Path) -> None:
        with file.open("wb") as out, self.db.cursor().copy("COPY memories TO STDOUT") as rows:
            for row in rows:
                out.write(row)

    def restore(self, file: Path) -> None:
        with self.db.transaction():
            self.db.execute("TRUNCATE memories")
            with self.db.cursor().copy("COPY memories FROM STDIN") as rows:
                rows.write(file.read_bytes())
            self._apply_deletions()  # before anyone can read what was restored

    def close(self) -> None:
        self.db.close()

    def _apply_deletions(self) -> None:
        self.db.execute("DELETE FROM memories WHERE id IN (SELECT id FROM deleted)")
