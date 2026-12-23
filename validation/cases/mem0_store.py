"""The real Mem0 library with local Qdrant, set up so that nothing leaves this machine.

Import this before anything from ``mem0``: it turns telemetry off and moves Mem0's home
directory into a temporary folder.
"""

from __future__ import annotations

import atexit
import logging
import math
import os
import re
import shutil
import tempfile
import zlib
from pathlib import Path
from typing import Any

_HOME = tempfile.mkdtemp(prefix="hollowtrace-mem0-home-")
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)
os.environ["MEM0_DIR"] = _HOME
os.environ["MEM0_TELEMETRY"] = "False"

from mem0 import Memory  # noqa: E402
from mem0.embeddings.base import EmbeddingBase  # noqa: E402

logging.getLogger("mem0").setLevel(logging.ERROR)

DIMENSIONS = 512
USER = {"user_id": "hollowtrace-test"}


class WordVectors(EmbeddingBase):
    """Deterministic embeddings: one dimension per hashed word. No model, no downloads."""

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        del memory_action
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"\w+", text.casefold()):
            vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
        length = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / length for value in vector]


def open_memory(folder: Path) -> Memory:
    """A Mem0 instance whose vectors and history live in ``folder``."""
    memory = Memory.from_config(
        {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "memories",
                    "path": str(folder / "qdrant"),
                    "embedding_model_dims": DIMENSIONS,
                    "on_disk": True,
                },
            },
            # Constructed but never called: every write uses infer=False.
            "llm": {"provider": "openai", "config": {"api_key": "offline"}},
            "embedder": {"provider": "openai", "config": {"api_key": "offline"}},
            "history_db_path": str(folder / "history.sqlite"),
        }
    )
    memory.embedding_model = WordVectors()
    return memory


def close_memory(memory: Memory) -> None:
    memory.close()
    memory.vector_store.client.close()


def remember(memory: Memory, text: str) -> str:
    """Store one memory exactly as written and return the ID that Mem0 assigned."""
    return str(memory.add(text, infer=False, **USER)["results"][0]["id"])


def retrieve(memory: Memory, query: str) -> list[str]:
    found: dict[str, Any] = memory.search(query, filters=USER, top_k=10)
    return [row["memory"] for row in found["results"]]


def everything(memory: Memory) -> list[str]:
    return sorted(row["memory"] for row in memory.get_all(filters=USER, top_k=100)["results"])
