"""Check that memories deleted from Mem0 stay deleted, and that users do not affect each other.

hollowtrace ghostmemory check_memory.py:open_store --scenario backup-restore --scenario shared-deletion --scenario separate-users

Uses the real library with local Qdrant. No account, model or network is needed.
"""  # noqa: E501

from __future__ import annotations

import atexit
import logging
import os
import re
import shutil
import tempfile
import zlib
from pathlib import Path

# Mem0 reads both when it is imported: no telemetry, and nothing written to the home directory.
os.environ["MEM0_TELEMETRY"] = "False"
os.environ["MEM0_DIR"] = tempfile.mkdtemp(prefix="mem0-check-")
atexit.register(shutil.rmtree, os.environ["MEM0_DIR"], ignore_errors=True)

from mem0 import Memory  # noqa: E402
from mem0.embeddings.base import EmbeddingBase  # noqa: E402
from memory_store import MemoryStore  # noqa: E402

from hollowtrace import Workspace  # noqa: E402

logging.getLogger("mem0").setLevel(logging.ERROR)  # it mentions every optional package
SIZE = 256


class WordCounts(EmbeddingBase):
    """Counts words into buckets. Needs no model and no download, and never changes."""

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        del memory_action
        vector = [0.0] * SIZE
        for word in re.findall(r"\w+", text.casefold()):
            vector[zlib.crc32(word.encode()) % SIZE] += 1.0
        return vector


def open_memory(folder: Path) -> Memory:
    vectors = {"path": str(folder / "qdrant"), "embedding_model_dims": SIZE, "on_disk": True}
    memory = Memory.from_config(
        {
            "vector_store": {"provider": "qdrant", "config": vectors},
            "history_db_path": str(folder / "history.sqlite"),
            # Mem0 wants both at the start. Neither is ever called here.
            "llm": {"provider": "openai", "config": {"api_key": "unused"}},
            "embedder": {"provider": "openai", "config": {"api_key": "unused"}},
        }
    )
    memory.embedding_model = WordCounts()
    return memory


class Adapter:
    """GhostMemory's view of one user."""

    name = "Mem0"

    def __init__(self, store: MemoryStore, user_id: str = "someone") -> None:
        self.store = store
        self.user_id = user_id
        self.delete = store.forget
        self.close = store.close

    def for_user(self, user_id: str) -> Adapter:
        return Adapter(self.store, user_id)

    def add(self, _: str, text: str) -> str:
        return self.store.remember(self.user_id, text)

    def search(self, query: str) -> list[str]:
        return self.store.recall(self.user_id, query)

    def reset(self) -> None:
        self.store.forget_user(self.user_id)


def open_store(workspace: Workspace) -> Adapter:
    deletions = workspace.outside_backup / "deletions.sqlite"
    return Adapter(MemoryStore(open_memory(workspace.data), deletions))
