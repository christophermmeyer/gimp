import pytest

from gimp_agent.config import DEFAULT_MODEL, AgentConfig


def test_from_env_requires_api_key():
    with pytest.raises(ValueError):
        AgentConfig.from_env(env={})


def test_from_env_defaults():
    config = AgentConfig.from_env(env={"ANTHROPIC_API_KEY": "sk-test"})
    assert config.anthropic_api_key == "sk-test"
    assert config.model == DEFAULT_MODEL
    assert config.gimp_binary == "gimp"
    assert config.gimp_timeout == 120
    assert config.max_iterations == 6


def test_from_env_overrides():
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
