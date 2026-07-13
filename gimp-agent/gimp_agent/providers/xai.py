"""xAI Grok adapter for the GIMP agent."""

from __future__ import annotations

from .openai import OpenAIClient

# xAI exposes an OpenAI-compatible chat completions API.
XAI_BASE_URL = "https://api.x.ai/v1"


class XAIClient(OpenAIClient):
    """Wraps the OpenAI SDK pointed at xAI's Grok API."""

    provider = "xai"
