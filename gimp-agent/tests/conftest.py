"""Shared test fixtures and fakes."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

# Make the package importable when running pytest from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gimp_agent.providers.base import LLMResponse, ToolCall


@dataclass
class FakeLLMClient:
    """Records calls and returns queued responses in order."""

    provider: str = "anthropic"
    _responses: list[LLMResponse] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "messages": list(messages),
                "tools": tools,
                "model": model,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            raise AssertionError("No more fake responses queued.")
        return self._responses.pop(0)


class FakeRunner:
    """Captures the Script-Fu scripts it is asked to run."""

    def __init__(self) -> None:
        self.scripts: list[str] = []

    def run_script_fu(self, script: str) -> SimpleNamespace:
        self.scripts.append(script)
        return SimpleNamespace(stdout="", stderr="", returncode=0)


def llm_response(
    text: str = "",
    *,
    tool_calls: list[ToolCall] | None = None,
    stop_reason: str = "completed",
) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=tool_calls or [],
        stop_reason=stop_reason,
    )


def tool_call(
    name: str,
    arguments: dict[str, Any],
    call_id: str = "tu_1",
) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


@pytest.fixture
def input_image(tmp_path) -> str:
    path = tmp_path / "photo.png"
    path.write_bytes(b"not-a-real-png")
    return str(path)
