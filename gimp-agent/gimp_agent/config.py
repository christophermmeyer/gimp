"""Configuration for the GIMP agent, sourced from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Default Claude model. Overridable via the ANTHROPIC_MODEL environment
# variable so the deployment can track newer model releases without code
# changes.
DEFAULT_MODEL = "claude-sonnet-4-5"


@dataclass
class AgentConfig:
    """Runtime configuration for the agent.

    Values are typically populated from environment variables so the same
    image can be deployed in different environments (local, Docker, CI)
    without code changes.
    """

    anthropic_api_key: str
    model: str = DEFAULT_MODEL
    gimp_binary: str = "gimp"
    gimp_timeout: int = 120
    max_iterations: int = 6
    max_tokens: int = 1024

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "AgentConfig":
        """Build a config from environment variables.

        Raises:
            ValueError: if the required ANTHROPIC_API_KEY is missing.
        """
        env = os.environ if env is None else env
        api_key = env.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Provide it via the environment "
                "(e.g. an .env file or Docker secret)."
            )
        return cls(
            anthropic_api_key=api_key,
            model=env.get("ANTHROPIC_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            gimp_binary=env.get("GIMP_BINARY", "gimp").strip() or "gimp",
            gimp_timeout=int(env.get("GIMP_TIMEOUT", "120")),
            max_iterations=int(env.get("AGENT_MAX_ITERATIONS", "6")),
            max_tokens=int(env.get("AGENT_MAX_TOKENS", "1024")),
        )
