"""Command-line interface for the GIMP agent."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .agent import GimpAgent
from .config import AgentConfig
from .gimp_runner import GimpRunner
from .providers import AnthropicClient, OpenAIClient, XAIClient
from .providers.xai import XAI_BASE_URL
from .tools import default_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gimp-agent",
        description=(
            "Edit an image by describing what you want in plain text. An LLM "
            "picks the right GIMP tool and the agent runs it."
        ),
    )
    parser.add_argument(
        "prompt",
        help="Plain-text description of what to do to the image.",
    )
    parser.add_argument(
        "-f",
        "--file",
        required=True,
        dest="file",
        help="Path to the input image.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="outputs",
        help="Directory for output images (default: ./outputs).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the configured model for the selected LLM provider.",
    )
    return parser


def _build_agent(config: AgentConfig) -> GimpAgent:
    # SDKs are imported lazily so that --help and unit tests don't require them.
    if config.provider == "anthropic":
        import anthropic

        llm = AnthropicClient(anthropic.Anthropic(api_key=config.anthropic_api_key))
    elif config.provider == "openai":
        import openai

        llm = OpenAIClient(openai.OpenAI(api_key=config.openai_api_key))
    elif config.provider == "xai":
        import openai

        llm = XAIClient(
            openai.OpenAI(api_key=config.xai_api_key, base_url=XAI_BASE_URL)
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {config.provider}")

    runner = GimpRunner(gimp_binary=config.gimp_binary, timeout=config.gimp_timeout)
    return GimpAgent(
        llm=llm,
        registry=default_registry(),
        runner=runner,
        model=config.model,
        max_iterations=config.max_iterations,
        max_tokens=config.max_tokens,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = AgentConfig.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.model:
        config.model = args.model

    agent = _build_agent(config)

    try:
        run = agent.process(args.prompt, args.file, output_dir=args.output_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Provider: {config.provider}")
    print(f"Model: {config.model}")
    print(f"Steps taken: {len(run.steps)}")
    for index, step in enumerate(run.steps, start=1):
        status = "ERROR" if step.error else "ok"
        detail = step.error or step.message
        print(f"  {index}. [{status}] {step.tool_name}({step.tool_input}) -> {detail}")
    print(f"Final image: {run.output_path}")
    print(f"Assistant: {run.final_message}")

    return 0 if run.stopped_reason == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
