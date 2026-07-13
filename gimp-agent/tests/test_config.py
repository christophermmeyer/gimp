import pytest

from gimp_agent.config import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_XAI_MODEL,
    AgentConfig,
)


def test_from_env_requires_anthropic_api_key():
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AgentConfig.from_env(env={})


def test_from_env_anthropic_defaults():
    config = AgentConfig.from_env(env={"ANTHROPIC_API_KEY": "sk-test"})
    assert config.provider == "anthropic"
    assert config.anthropic_api_key == "sk-test"
    assert config.model == DEFAULT_ANTHROPIC_MODEL
    assert config.gimp_binary == "gimp"
    assert config.gimp_timeout == 120
    assert config.max_iterations == 6


def test_from_env_anthropic_overrides():
    config = AgentConfig.from_env(
        env={
            "ANTHROPIC_API_KEY": "sk-test",
            "ANTHROPIC_MODEL": "claude-custom",
            "GIMP_BINARY": "/usr/bin/gimp",
            "GIMP_TIMEOUT": "45",
            "AGENT_MAX_ITERATIONS": "10",
        }
    )
    assert config.model == "claude-custom"
    assert config.gimp_binary == "/usr/bin/gimp"
    assert config.gimp_timeout == 45
    assert config.max_iterations == 10


def test_from_env_openai_requires_api_key():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        AgentConfig.from_env(env={"LLM_PROVIDER": "openai"})


def test_from_env_openai_defaults():
    config = AgentConfig.from_env(
        env={"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-openai-test"}
    )
    assert config.provider == "openai"
    assert config.openai_api_key == "sk-openai-test"
    assert config.model == DEFAULT_OPENAI_MODEL


def test_from_env_openai_overrides():
    config = AgentConfig.from_env(
        env={
            "LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-openai-test",
            "OPENAI_MODEL": "gpt-4.1",
        }
    )
    assert config.model == "gpt-4.1"


def test_from_env_xai_requires_api_key():
    with pytest.raises(ValueError, match="XAI_API_KEY"):
        AgentConfig.from_env(env={"LLM_PROVIDER": "xai"})


def test_from_env_xai_defaults():
    config = AgentConfig.from_env(
        env={"LLM_PROVIDER": "xai", "XAI_API_KEY": "xai-test"}
    )
    assert config.provider == "xai"
    assert config.xai_api_key == "xai-test"
    assert config.model == DEFAULT_XAI_MODEL


def test_from_env_xai_overrides():
    config = AgentConfig.from_env(
        env={
            "LLM_PROVIDER": "xai",
            "XAI_API_KEY": "xai-test",
            "XAI_MODEL": "grok-4.5",
        }
    )
    assert config.model == "grok-4.5"


def test_from_env_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        AgentConfig.from_env(env={"LLM_PROVIDER": "gemini", "ANTHROPIC_API_KEY": "sk-test"})
