"""GIMP LLM agent.

A small agent that turns plain-text image editing requests into concrete
GIMP operations. A prompt and an image are sent to Anthropic's Claude, which
decides which registered GIMP tool to call (and with which parameters). The
agent then executes that tool by driving GIMP in headless batch mode.
"""

from .agent import AgentRun, AgentStep, GimpAgent
from .config import AgentConfig
from .gimp_runner import GimpExecutionError, GimpRunner
from .tools import ToolRegistry, default_registry

__all__ = [
    "AgentConfig",
    "AgentRun",
    "AgentStep",
    "GimpAgent",
    "GimpExecutionError",
    "GimpRunner",
    "ToolRegistry",
    "default_registry",
]

__version__ = "0.1.0"
