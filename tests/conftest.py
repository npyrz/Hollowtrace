"""Shared fixtures. Every test runs without network access."""

from __future__ import annotations

import socket
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any attempt to reach another machine. Loopback stays open for asyncio."""
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
            raise AssertionError("a test tried to open a network connection")
        real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
