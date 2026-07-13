"""The agent: orchestrates Claude tool-use over GIMP tools."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .gimp_runner import GimpRunner
from .tools import ToolRegistry

SYSTEM_PROMPT = (
    "You are an image-editing assistant that manipulates a single image using "
    "GIMP tools. The user gives a plain-text request describing what they want "
    "done to the image. Decide which tool(s) to call and with what parameters. "
    "Only use the provided tools to modify the image; do not invent file paths "
    "-- the tools already operate on the user's image. If the request is "
    "ambiguous, choose sensible defaults and briefly explain your choice. When "
    "you are finished, reply with a short summary of what you did."
)


@dataclass
class AgentStep:
    """A single tool invocation performed during a run."""

    tool_name: str
    tool_input: dict[str, Any]
    output_path: str
    message: str
    error: str | None = None


@dataclass
class AgentRun:
    """The result of processing a request."""

    final_message: str
    output_path: str
    steps: list[AgentStep] = field(default_factory=list)
    stopped_reason: str = "completed"


def _text_from_content(content: Any) -> str:
    """Extract concatenated text from an assistant message's content blocks."""
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    return "\n".join(p for p in parts if p).strip()


class GimpAgent:
    """Drives a Claude tool-use loop to edit an image with GIMP."""

    def __init__(
        self,
        client: Any,
        registry: ToolRegistry,
        runner: GimpRunner,
        model: str,
        system_prompt: str = SYSTEM_PROMPT,
        max_iterations: int = 6,
        max_tokens: int = 1024,
    ) -> None:
        self.client = client
        self.registry = registry
        self.runner = runner
        self.model = model
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens

    def process(
        self,
        prompt: str,
        input_path: str,
        output_dir: str = "outputs",
    ) -> AgentRun:
        """Process a plain-text request against an input image.

        The agent chains tool calls: each tool operates on the most recent
        version of the image, so multi-step edits accumulate.
        """
        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"Input image not found: {input_path}")
        os.makedirs(output_dir, exist_ok=True)

        current_path = input_path
        steps: list[AgentStep] = []
        tools = self.registry.anthropic_schemas()
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": self._build_user_message(prompt, input_path),
            }
        ]

        for iteration in range(self.max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                tools=tools,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if getattr(response, "stop_reason", None) != "tool_use":
                return AgentRun(
                    final_message=_text_from_content(response.content),
                    output_path=current_path,
                    steps=steps,
                    stopped_reason="completed",
                )

            tool_results: list[dict[str, Any]] = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                current_path, step = self._execute_tool(
                    block, current_path, output_dir, iteration
                )
                steps.append(step)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": step.error or step.message,
                        **({"is_error": True} if step.error else {}),
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        return AgentRun(
            final_message=(
                "Reached the maximum number of tool iterations "
                f"({self.max_iterations}) before completing."
            ),
            output_path=current_path,
            steps=steps,
            stopped_reason="max_iterations",
        )

    def _execute_tool(
        self,
        block: Any,
        current_path: str,
        output_dir: str,
        iteration: int,
    ) -> tuple[str, AgentStep]:
        """Execute a single tool_use block, returning the new current path."""
        tool_input = dict(getattr(block, "input", {}) or {})
        try:
            tool = self.registry.get(block.name)
        except KeyError as exc:
            return current_path, AgentStep(
                tool_name=block.name,
                tool_input=tool_input,
                output_path=current_path,
                message="",
                error=str(exc),
            )

        output_path = self._next_output_path(
            output_dir, current_path, tool.name, iteration
        )
        try:
            result = tool.run(current_path, output_path, tool_input, self.runner)
        except Exception as exc:  # noqa: BLE001 - surface any tool failure to the LLM
            return current_path, AgentStep(
                tool_name=tool.name,
                tool_input=tool_input,
                output_path=current_path,
                message="",
                error=f"{type(exc).__name__}: {exc}",
            )

        return result.output_path, AgentStep(
            tool_name=tool.name,
            tool_input=tool_input,
            output_path=result.output_path,
            message=result.message,
        )

    @staticmethod
    def _build_user_message(prompt: str, input_path: str) -> str:
        filename = os.path.basename(input_path)
        return (
            f"The user uploaded an image named '{filename}'.\n\n"
            f"User request:\n{prompt}"
        )

    @staticmethod
    def _next_output_path(
        output_dir: str,
        current_path: str,
        tool_name: str,
        iteration: int,
    ) -> str:
        base = os.path.basename(current_path)
        stem, ext = os.path.splitext(base)
        # Strip any prior step suffix to avoid ever-growing filenames.
        stem = stem.split("__step")[0]
        ext = ext or ".png"
        return os.path.join(output_dir, f"{stem}__step{iteration + 1}_{tool_name}{ext}")
