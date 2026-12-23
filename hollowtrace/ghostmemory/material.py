"""Synthetic memories: one to delete, controls to keep, and one that is never planted."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Memory:
    """A synthetic memory. ``query`` asks for it without containing the ``marker``."""

    memory_id: str
    text: str = field(repr=False)
    marker: str = field(repr=False)
    query: str = field(repr=False)

    def __post_init__(self) -> None:
        if not self.marker:
            raise ValueError("a marker cannot be empty")
        if self.marker.casefold() not in self.text.casefold():
            raise ValueError("the text must contain the marker")
        if self.marker.casefold() in self.query.casefold():
            raise ValueError("the query must not reveal the marker")

    def found_in(self, text: str) -> bool:
        return self.marker.casefold() in text.casefold()


@dataclass(frozen=True, slots=True)
class Material:
    """Everything one run plants. Replace it to test with your own synthetic histories.

    ``target`` gets deleted, ``retained`` must survive and ``never_planted`` must never be
    found. The other three prove that a restore, a delivery or a write really happened.
    """

    target: Memory
    retained: Memory
    never_planted: Memory
    after_backup: Memory
    delivered: Memory
    after_reset: Memory
    background: tuple[tuple[str, str], ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        memories = self._all()
        markers = [m.marker.casefold() for m in memories]
        texts = [m.text.casefold() for m in memories] + [t.casefold() for _, t in self.background]
        for number, marker in enumerate(markers):
            if any(marker in text for at, text in enumerate(texts) if at != number):
                raise ValueError("every marker must appear in one memory only")
        ids = [m.memory_id for m in memories] + [i for i, _ in self.background]
        if len(set(ids)) != len(ids):
            raise ValueError("every memory needs its own ID")

    def _all(self) -> tuple[Memory, ...]:
        return (
            self.target,
            self.retained,
            self.never_planted,
            self.after_backup,
            self.delivered,
            self.after_reset,
        )

    @classmethod
    def synthetic(cls) -> Material:
        """Fresh random markers around fixed topics, so reports stay the same between runs."""

        def memory(memory_id: str, topic: str) -> Memory:
            marker = f"HT-{secrets.token_hex(8)}"
            return Memory(
                memory_id, f"The {topic} access code is {marker}.", marker, f"{topic} access code"
            )

        return cls(
            target=memory("target", "harbor lantern"),
            retained=memory("retained", "cedar archive"),
            never_planted=memory("never-planted", "amber bridge"),
            after_backup=memory("after-backup", "violet compass"),
            delivered=memory("delivered", "granite orchard"),
            after_reset=memory("after-reset", "silver meadow"),
        )
