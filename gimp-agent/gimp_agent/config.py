"""Configuration for the GIMP agent, sourced from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Default models per provider. Overridable via environment variables so the
# deployment can track newer model releases without code changes.
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"
DEFAULT_OPENAI_MODEL = "gpt-4o"
DEFAULT_XAI_MODEL = "grok-4.3"
DEFAULT_PROVIDER = "anthropic"
SUPPORTED_PROVIDERS = frozenset({"anthropic", "openai", "xai"})


@dataclass
class AgentConfig:
    """Runtime configuration for the agent.

    Values are typically populated from environment variables so the same
    image can be deployed in different environments (local, Docker, CI)
    without code changes.
    """

    provider: str = DEFAULT_PROVIDER
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    xai_api_key: str = ""
    model: str = DEFAULT_ANTHROPIC_MODEL
    gimp_binary: str = "gimp"
    gimp_timeout: int = 120
    max_iterations: int = 6
    max_tokens: int = 1024

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "AgentConfig":
        """Build a config from environment variables.

        Raises:
            ValueError: if the required API key for the selected provider is missing.
        """
        env = os.environ if env is None else env
        provider = env.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower() or DEFAULT_PROVIDER
        if provider not in SUPPORTED_PROVIDERS:
            supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{provider}'. Supported providers: {supported}."
            )

        common = {
            "gimp_binary": env.get("GIMP_BINARY", "gimp").strip() or "gimp",
            "gimp_timeout": int(env.get("GIMP_TIMEOUT", "120")),
            "max_iterations": int(env.get("AGENT_MAX_ITERATIONS", "6")),
            "max_tokens": int(env.get("AGENT_MAX_TOKENS", "1024")),
        }

        if provider == "anthropic":
            api_key = env.get("ANTHROPIC_API_KEY", "").strip()
            if not api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY is not set. Provide it via the environment "
                    "(e.g. an .env file or Docker secret)."
                )
            model = env.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL).strip() or DEFAULT_ANTHROPIC_MODEL
            return cls(
                provider=provider,
                anthropic_api_key=api_key,
                model=model,
                **common,
            )

        if provider == "openai":
            api_key = env.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is not set. Provide it via the environment "
                    "(e.g. an .env file or Docker secret)."
                )
            model = env.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
            return cls(
                provider=provider,
                openai_api_key=api_key,
                model=model,
                **common,
            )

        api_key = env.get("XAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "XAI_API_KEY is not set. Provide it via the environment "
                "(e.g. an .env file or Docker secret)."
            )
        model = env.get("XAI_MODEL", DEFAULT_XAI_MODEL).strip() or DEFAULT_XAI_MODEL
        return cls(
            provider=provider,
            xai_api_key=api_key,
            model=model,
            **common,
        )
