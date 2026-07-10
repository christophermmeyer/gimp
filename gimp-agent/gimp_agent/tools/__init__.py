"""Tool implementations and registry for the GIMP agent."""

from __future__ import annotations

from .base import Tool, ToolResult
from .registry import ToolRegistry
from .resize import ResizeTool


def default_registry() -> ToolRegistry:
    """Build a registry populated with the built-in tools.

    New tools should be added here so they are exposed to the agent.
    """
    return ToolRegistry(
        [
            ResizeTool(),
        ]
    )


__all__ = [
    "Tool",
    "ToolResult",
    "ToolRegistry",
    "ResizeTool",
    "default_registry",
]
