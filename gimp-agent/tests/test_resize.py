import pytest

from gimp_agent.tools.resize import ResizeTool
from tests.conftest import FakeRunner


def test_build_script_percentage():
    tool = ResizeTool()
    script = tool.build_script("in.png", "out.png", {"percentage": 50})
    assert "gimp-file-load" in script
    assert "(pct 50.0)" in script
    assert "(tw -1)" in script
    assert "(th -1)" in script
    assert "gimp-image-scale" in script
    assert "gimp-file-save" in script


def test_build_script_width_height_keep_aspect_default():
    tool = ResizeTool()
    script = tool.build_script("in.png", "out.png", {"width": 300, "height": 200})
    assert "(tw 300)" in script
    assert "(th 200)" in script
    assert "(keep TRUE)" in script


def test_build_script_keep_aspect_false():
    tool = ResizeTool()
    script = tool.build_script(
        "in.png", "out.png", {"width": 300, "height": 200, "keep_aspect_ratio": False}
    )
    assert "(keep FALSE)" in script


def test_build_script_requires_a_dimension():
    tool = ResizeTool()
    with pytest.raises(ValueError):
        tool.build_script("in.png", "out.png", {})


def test_paths_are_quoted_and_escaped():
    tool = ResizeTool()
    script = tool.build_script('weird name".png', "out.png", {"width": 10})
    assert '\\"' in script  # embedded quote was escaped


def test_run_invokes_runner_and_returns_result():
    tool = ResizeTool()
    runner = FakeRunner()
    result = tool.run("in.png", "out.png", {"width": 100}, runner)
    assert result.output_path == "out.png"
    assert len(runner.scripts) == 1
    assert "gimp-image-scale" in runner.scripts[0]
    assert result.metadata["requested"] == {"width": 100}
