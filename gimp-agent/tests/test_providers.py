"""Tests for LLM provider adapters."""

from __future__ import annotations

from types import SimpleNamespace

from gimp_agent.providers.anthropic import AnthropicClient
from gimp_agent.providers.openai import OpenAIClient
from gimp_agent.providers.xai import XAIClient


def _anthropic_tool_use_block(name: str, tool_input: dict, block_id: str) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def test_anthropic_client_converts_tool_results():
    captured: dict = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                content=[
                    SimpleNamespace(type="text", text="done"),
                ],
                stop_reason="end_turn",
            )

    client = AnthropicClient(SimpleNamespace(messages=FakeMessages()))
    client.complete(
        system="sys",
        messages=[
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": "working",
                "tool_calls": [
                    {"id": "tu_1", "name": "resize_image", "arguments": {"width": 10}}
                ],
            },
            {"role": "tool", "tool_call_id": "tu_1", "content": "ok"},
        ],
        tools=[{"name": "resize_image"}],
        model="claude-test",
        max_tokens=100,
    )

    tool_result_message = captured["messages"][-1]
    assert tool_result_message["role"] == "user"
    assert tool_result_message["content"][0]["type"] == "tool_result"
    assert tool_result_message["content"][0]["tool_use_id"] == "tu_1"


def test_openai_client_maps_tool_calls():
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="I'll resize it.",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="resize_image",
                                        arguments='{"width": 100}',
                                    ),
                                )
                            ],
                        ),
                    )
                ]
            )

    client = OpenAIClient(SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())))
    response = client.complete(
        system="sys",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "resize_image"}}],
        model="gpt-4o",
        max_tokens=100,
    )

    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].name == "resize_image"
    assert response.tool_calls[0].arguments == {"width": 100}
    assert captured["messages"][0]["role"] == "system"


def test_xai_client_inherits_openai_behavior():
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="done", tool_calls=None),
                    )
                ]
            )

    client = XAIClient(SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())))
    response = client.complete(
        system="sys",
        messages=[{"role": "user", "content": "hello"}],
        tools=[],
        model="grok-4.3",
        max_tokens=100,
    )

    assert client.provider == "xai"
    assert response.stop_reason == "completed"
    assert response.text == "done"
