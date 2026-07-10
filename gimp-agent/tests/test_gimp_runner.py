import subprocess
from types import SimpleNamespace

import pytest

from gimp_agent.gimp_runner import GimpExecutionError, GimpRunner


def test_build_command_uses_batch_flags():
    runner = GimpRunner(gimp_binary="gimp")
    cmd = runner.build_command("(script)")
    assert cmd[0] == "gimp"
    assert "-i" in cmd
    assert "-b" in cmd
    assert "(script)" in cmd
    assert cmd[-1] == "(gimp-quit 0)"


def test_run_script_fu_success(monkeypatch):
    runner = GimpRunner()

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(stdout="done", stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = runner.run_script_fu("(noop)")
    assert result.returncode == 0
    assert result.stdout == "done"


def test_run_script_fu_nonzero_raises(monkeypatch):
    runner = GimpRunner()

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(stdout="", stderr="boom", returncode=1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(GimpExecutionError):
        runner.run_script_fu("(noop)")


def test_run_script_fu_error_marker_raises(monkeypatch):
    runner = GimpRunner()

    def fake_run(cmd, **kwargs):
        return SimpleNamespace(
            stdout="",
            stderr="batch command experienced an execution error",
            returncode=0,
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(GimpExecutionError):
        runner.run_script_fu("(noop)")


def test_run_script_fu_missing_binary_raises(monkeypatch):
    runner = GimpRunner(gimp_binary="definitely-not-gimp")

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(GimpExecutionError):
        runner.run_script_fu("(noop)")


def test_run_script_fu_timeout_raises(monkeypatch):
    runner = GimpRunner(timeout=1)

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(GimpExecutionError):
        runner.run_script_fu("(noop)")
