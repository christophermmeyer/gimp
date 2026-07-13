"""Base classes for GIMP agent tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..gimp_runner import GimpRunner


@dataclass
class ToolResult:
    """Outcome of running a tool on an image."""

    output_path: str
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    """A single image-manipulation capability backed by GIMP.

    Each tool advertises a JSON schema (``input_schema``) describing the
    semantic parameters the LLM may set. The image input/output paths are
    supplied by the agent, not the model, so the schema never contains file
    paths.
    """

    #: Unique tool name exposed to the LLM.
    name: str
    #: Human/LLM-facing description of what the tool does and when to use it.
    description: str
    #: JSON schema (Anthropic tool ``input_schema``) for the tool parameters.
    input_schema: dict[str, Any]

    @abstractmethod
    def run(
        self,
        input_path: str,
        output_path: str,
        params: dict[str, Any],
        runner: GimpRunner,
    ) -> ToolResult:
        """Execute the tool.

        Args:
            input_path: Path to the source image.
            output_path: Path where the result should be written.
            params: Validated parameters provided by the LLM.
            runner: The GIMP runner used to execute Script-Fu.
        """

    def to_anthropic_schema(self) -> dict[str, Any]:
        """Return the Anthropic tool definition for this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def to_openai_schema(self) -> dict[str, Any]:
        """Return the OpenAI tool definition for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }
