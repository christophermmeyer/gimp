"""Anthropic Claude adapter for the GIMP agent."""

from __future__ import annotations

import json
from typing import Any

from .base import LLMResponse, ToolCall


def _text_from_content(content: Any) -> str:
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    return "\n".join(p for p in parts if p).strip()


class AnthropicClient:
    """Wraps the Anthropic SDK behind the provider-neutral interface."""

    provider = "anthropic"

    def __init__(self, client: Any) -> None:
        self._client = client

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        max_tokens: int,
    ) -> LLMResponse:
        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=self._to_anthropic_messages(messages),
        )
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=dict(getattr(block, "input", {}) or {}),
                )
            )
        return LLMResponse(
            text=_text_from_content(response.content),
            tool_calls=tool_calls,
            stop_reason=getattr(response, "stop_reason", "completed"),
        )

    @staticmethod
    def _to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def flush_tool_results() -> None:
            if pending_tool_results:
                converted.append({"role": "user", "content": list(pending_tool_results)})
                pending_tool_results.clear()

        for message in messages:
            role = message["role"]
            if role == "user":
                flush_tool_results()
                converted.append({"role": "user", "content": message["content"]})
            elif role == "assistant":
                flush_tool_results()
                content: list[dict[str, Any]] = []
                text = message.get("content", "")
                if text:
                    content.append({"type": "text", "text": text})
                for tool_call in message.get("tool_calls", []):
                    content.append(
                        {
                            "type": "tool_use",
                            "id": tool_call["id"],
                            "name": tool_call["name"],
                            "input": tool_call["arguments"],
                        }
                    )
                converted.append({"role": "assistant", "content": content})
            elif role == "tool":
                pending_tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": message["tool_call_id"],
                        "content": message["content"],
                        **({"is_error": True} if message.get("is_error") else {}),
                    }
                )

        flush_tool_results()
        return converted
