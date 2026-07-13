"""Provider-neutral types for LLM tool-use."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized response from an LLM completion with optional tool calls."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "completed"


class LLMClient(Protocol):
    """Minimal interface the agent uses to talk to any supported LLM provider."""

    provider: str

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int,
    ) -> LLMResponse:
        """Run one completion turn, returning text and any tool calls."""
