"""OpenAI GPT adapter for the GIMP agent."""

from __future__ import annotations

import json
from typing import Any

from .base import LLMResponse, ToolCall


class OpenAIClient:
    """Wraps the OpenAI SDK behind the provider-neutral interface."""

    provider = "openai"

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
        response = self._client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, *self._to_openai_messages(messages)],
            tools=tools or None,
        )
        choice = response.choices[0]
        message = choice.message
        tool_calls: list[ToolCall] = []
        for tool_call in message.tool_calls or []:
            arguments = tool_call.function.arguments
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")
            tool_calls.append(
                ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=dict(arguments or {}),
                )
            )
        finish_reason = choice.finish_reason or "stop"
        stop_reason = "tool_use" if finish_reason == "tool_calls" else "completed"
        return LLMResponse(
            text=(message.content or "").strip(),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
        )

    @staticmethod
    def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message["role"]
            if role == "user":
                converted.append({"role": "user", "content": message["content"]})
            elif role == "assistant":
                openai_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.get("content") or None,
                }
                tool_calls = message.get("tool_calls")
                if tool_calls:
                    openai_message["tool_calls"] = [
                        {
                            "id": tool_call["id"],
                            "type": "function",
                            "function": {
                                "name": tool_call["name"],
                                "arguments": json.dumps(tool_call["arguments"]),
                            },
                        }
                        for tool_call in tool_calls
                    ]
                converted.append(openai_message)
            elif role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message["tool_call_id"],
                        "content": message["content"],
                    }
                )
        return converted
