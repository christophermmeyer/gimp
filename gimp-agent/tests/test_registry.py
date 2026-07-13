import pytest

from gimp_agent.tools import default_registry
from gimp_agent.tools.base import Tool, ToolResult
from gimp_agent.tools.registry import ToolRegistry


class _DummyTool(Tool):
    name = "dummy"
    description = "dummy tool"
    input_schema = {"type": "object", "properties": {}}

    def run(self, input_path, output_path, params, runner):
        return ToolResult(output_path=output_path, message="ok")


def test_register_and_get():
    registry = ToolRegistry([_DummyTool()])
    assert "dummy" in registry
    assert registry.get("dummy").name == "dummy"
    assert registry.names() == ["dummy"]
    assert len(registry) == 1


def test_duplicate_registration_raises():
    registry = ToolRegistry([_DummyTool()])
    with pytest.raises(ValueError):
        registry.register(_DummyTool())


def test_unknown_tool_raises():
    registry = ToolRegistry()
    with pytest.raises(KeyError):
        registry.get("missing")


def test_default_registry_has_resize():
    registry = default_registry()
    assert "resize_image" in registry
    schemas = registry.anthropic_schemas()
    names = {s["name"] for s in schemas}
    assert "resize_image" in names
    for schema in schemas:
        assert set(schema) == {"name", "description", "input_schema"}


def test_openai_schemas():
    registry = default_registry()
    schemas = registry.openai_schemas()
    assert schemas[0]["type"] == "function"
    assert schemas[0]["function"]["name"] == "resize_image"


def test_xai_uses_openai_schemas():
    registry = default_registry()
    schemas = registry.tool_schemas("xai")
    assert schemas[0]["type"] == "function"
    assert schemas[0]["function"]["name"] == "resize_image"
