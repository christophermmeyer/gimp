from gimp_agent.agent import GimpAgent
from gimp_agent.tools import default_registry
from tests.conftest import (
    FakeClient,
    FakeRunner,
    response,
    text_block,
    tool_use_block,
)


def _agent(responses):
    return GimpAgent(
        client=FakeClient(responses),
        registry=default_registry(),
        runner=FakeRunner(),
        model="test-model",
        max_iterations=4,
    )


def test_single_tool_call_then_finish(input_image, tmp_path):
    responses = [
        response(
            [
                text_block("I'll resize it."),
                tool_use_block("resize_image", {"width": 100}, "tu_1"),
            ],
            stop_reason="tool_use",
        ),
        response([text_block("Done: resized to 100px wide.")], stop_reason="end_turn"),
    ]
    agent = _agent(responses)
    run = agent.process("make it 100px wide", input_image, output_dir=str(tmp_path / "out"))

    assert run.stopped_reason == "completed"
    assert run.final_message == "Done: resized to 100px wide."
    assert len(run.steps) == 1
    assert run.steps[0].tool_name == "resize_image"
    assert run.steps[0].error is None
    assert run.output_path.endswith("__step1_resize_image.png")


def test_tool_error_is_reported_to_model(input_image, tmp_path):
    # Missing dimensions -> ResizeTool raises ValueError -> reported as error.
    responses = [
        response(
            [tool_use_block("resize_image", {}, "tu_1")],
            stop_reason="tool_use",
        ),
        response([text_block("Sorry, that failed.")], stop_reason="end_turn"),
    ]
    agent = _agent(responses)
    run = agent.process("resize somehow", input_image, output_dir=str(tmp_path / "out"))

    assert len(run.steps) == 1
    assert run.steps[0].error is not None
    # The error is passed back to the model as a tool_result with is_error.
    second_call = agent.client.messages.calls[1]
    tool_result = second_call["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True


def test_unknown_tool_is_handled(input_image, tmp_path):
    responses = [
        response(
            [tool_use_block("does_not_exist", {}, "tu_1")],
            stop_reason="tool_use",
        ),
        response([text_block("ok")], stop_reason="end_turn"),
    ]
    agent = _agent(responses)
    run = agent.process("do something", input_image, output_dir=str(tmp_path / "out"))
    assert run.steps[0].error is not None
    assert "does_not_exist" in run.steps[0].error


def test_multi_step_chains_output_paths(input_image, tmp_path):
    responses = [
        response([tool_use_block("resize_image", {"width": 200}, "tu_1")], "tool_use"),
        response([tool_use_block("resize_image", {"percentage": 50}, "tu_2")], "tool_use"),
        response([text_block("all done")], "end_turn"),
    ]
    agent = _agent(responses)
    run = agent.process("resize twice", input_image, output_dir=str(tmp_path / "out"))

    assert len(run.steps) == 2
    # Second step should operate on the first step's output and not compound
    # the "__step" suffix.
    assert run.steps[1].output_path.endswith("__step2_resize_image.png")
    assert "__step1" not in run.steps[1].output_path.split("__step2")[0]


def test_max_iterations_guard(input_image, tmp_path):
    # Always ask for a tool -> never terminates on its own.
    responses = [
        response([tool_use_block("resize_image", {"width": 10}, f"tu_{i}")], "tool_use")
        for i in range(4)
    ]
    agent = _agent(responses)
    run = agent.process("loop", input_image, output_dir=str(tmp_path / "out"))
    assert run.stopped_reason == "max_iterations"
    assert len(run.steps) == 4


def test_tools_are_passed_to_client(input_image, tmp_path):
    responses = [response([text_block("nothing to do")], "end_turn")]
    agent = _agent(responses)
    agent.process("hello", input_image, output_dir=str(tmp_path / "out"))
    call = agent.client.messages.calls[0]
    tool_names = {t["name"] for t in call["tools"]}
    assert "resize_image" in tool_names
    assert call["model"] == "test-model"
