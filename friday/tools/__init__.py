"""Tools module: Extensible tool framework for LLM."""

from friday.tools.base import BaseTool, ToolDefinition, ToolParameter, ToolRegistry
from friday.tools.notes import NotesTool
from friday.tools.generic_tools import (
    GENERIC_TOOLS,
    TOOL_DESCRIPTIONS,
)

__all__ = [
    "BaseTool",
    "ToolDefinition",
    "ToolParameter",
    "ToolRegistry",
    "NotesTool",
    # Generic tools
    "GENERIC_TOOLS",
    "TOOL_DESCRIPTIONS",
]

