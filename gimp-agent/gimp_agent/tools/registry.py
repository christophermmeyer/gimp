"""Registry mapping tool names to tool implementations."""

from __future__ import annotations

from typing import Any

from .base import Tool


class ToolRegistry:
    """Holds the set of tools available to the agent."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """Register a tool, keyed by its name."""
        if tool.name in self._tools:
            raise ValueError(f"A tool named '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        """Look up a tool by name."""
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"No tool named '{name}' is registered.") from exc

    def names(self) -> list[str]:
        """Return the registered tool names."""
        return list(self._tools)

    def anthropic_schemas(self) -> list[dict[str, Any]]:
        """Return all tool definitions in Anthropic's tool schema format."""
        return [tool.to_anthropic_schema() for tool in self._tools.values()]

    def openai_schemas(self) -> list[dict[str, Any]]:
        """Return all tool definitions in OpenAI's tool schema format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def tool_schemas(self, provider: str) -> list[dict[str, Any]]:
        """Return tool definitions for the given LLM provider."""
        if provider in {"openai", "xai"}:
            return self.openai_schemas()
        return self.anthropic_schemas()

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools
