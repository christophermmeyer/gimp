"""Thin wrapper around GIMP's headless (batch) mode.

GIMP is executed with no user interface and fed a Script-Fu expression. This
keeps the agent decoupled from any particular GIMP Python binding version and
works with the stock ``gimp`` package shipped by most Linux distributions.
"""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass


class GimpExecutionError(RuntimeError):
    """Raised when a GIMP batch invocation fails."""


@dataclass
class GimpResult:
    """Result of a GIMP batch invocation."""

    stdout: str
    stderr: str
    returncode: int


class GimpRunner:
    """Runs Script-Fu snippets through GIMP in batch mode."""

    def __init__(self, gimp_binary: str = "gimp", timeout: int = 120) -> None:
        self.gimp_binary = gimp_binary
        self.timeout = timeout

    def build_command(self, script: str) -> list[str]:
        """Build the argv used to invoke GIMP for a Script-Fu snippet.

        Flags:
            -i  run without a user interface
            -d  do not load data (brushes, gradients, ...) -> faster startup
            -f  do not load fonts -> faster startup
            -b  batch command (the Script-Fu expression)

        The final ``(gimp-quit 0)`` guarantees GIMP exits after the script,
        even if the snippet itself does not call it.
        """
        return [
            self.gimp_binary,
            "-i",
            "-d",
            "-f",
            "-b",
            script,
            "-b",
            "(gimp-quit 0)",
        ]

    def run_script_fu(self, script: str) -> GimpResult:
        """Execute a Script-Fu snippet, returning captured output.

        Raises:
            GimpExecutionError: if GIMP exits non-zero, times out, or is not
                installed.
        """
        command = self.build_command(script)
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GimpExecutionError(
                f"GIMP binary '{self.gimp_binary}' not found. Is GIMP installed?"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise GimpExecutionError(
                f"GIMP timed out after {self.timeout}s running: {shlex.join(command)}"
            ) from exc

        # GIMP occasionally reports batch errors on stderr while still exiting
        # zero, so treat an explicit error marker as a failure too.
        if completed.returncode != 0 or "batch command experienced an execution error" in (
            completed.stderr or ""
        ):
            raise GimpExecutionError(
                "GIMP batch execution failed "
                f"(exit code {completed.returncode}).\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )

        return GimpResult(
            stdout=completed.stdout,
            stderr=completed.stderr,
            returncode=completed.returncode,
        )
