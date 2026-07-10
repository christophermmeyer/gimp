"""Shared test fixtures and fakes."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from typing import Any

import pytest

# Make the package importable when running pytest from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name: str, tool_input: dict[str, Any], block_id: str = "tu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def response(content: list[Any], stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(content=content, stop_reason=stop_reason)


class FakeMessages:
    """Records calls and returns queued responses in order."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        # Snapshot messages: the agent mutates the same list across calls.
        snapshot = dict(kwargs)
        if "messages" in snapshot:
            snapshot["messages"] = list(snapshot["messages"])
        self.calls.append(snapshot)
        if not self._responses:
            raise AssertionError("No more fake responses queued.")
        return self._responses.pop(0)


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.messages = FakeMessages(responses)


class FakeRunner:
    """Captures the Script-Fu scripts it is asked to run."""

    def __init__(self) -> None:
        self.scripts: list[str] = []

    def run_script_fu(self, script: str) -> SimpleNamespace:
        self.scripts.append(script)
        return SimpleNamespace(stdout="", stderr="", returncode=0)


@pytest.fixture
def input_image(tmp_path) -> str:
    path = tmp_path / "photo.png"
    path.write_bytes(b"not-a-real-png")
    return str(path)
