"""
Tools Base Interface

Extensible framework for MCP-compatible tools.
Tools are functions the LLM can invoke to take actions.

Currently supports:
- Note-taking (built-in)
- Future: Web search, calculator, file operations, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import logging


logger = logging.getLogger(__name__)


@dataclass
class ToolParameter:
    """Description of a tool parameter."""
    name: str
    type: str  # "string", "number", "boolean", "array", "object"
    description: str
    required: bool = False
    enum: Optional[List[str]] = None
    default: Any = None


@dataclass
class ToolDefinition:
    """Complete tool definition for LLM consumption."""
    name: str
    description: str
    parameters: List[ToolParameter]
    category: str = "general"


class BaseTool(ABC):
    """
    Abstract base class for tools callable by the LLM.
    
    Tools are actions the agent can take:
    - Creating/updating notes
    - Setting reminders
    - Calling external APIs (web, calculator, etc.)
    - File operations
    
    Each tool must define its signature (input/output) and implementation.
    """
    
    @abstractmethod
    def get_definition(self) -> ToolDefinition:
        """
        Get tool definition for LLM consumption.
        
        Returns:
            ToolDefinition with name, description, parameters
        """
        pass
    
    @abstractmethod
    async def execute(self, **kwargs) -> str:
        """
        Execute the tool with given parameters.
        
        Args:
            **kwargs: Tool-specific parameters (from LLM)
            
        Returns:
            str: Result message for the LLM
        """
        pass
    
    async def call(self, **kwargs) -> str:
        """
        Public interface for tool execution.
        
        Args:
            **kwargs: Tool parameters
            
        Returns:
            str: Result
        """
        return await self.execute(**kwargs)


class ToolRegistry:
    """
    Registry for managing available tools.
    
    The LLM can inspect this registry to see what tools are available,
    then request tool execution via the agent.
    """
    
    def __init__(self):
        """Initialize empty tool registry."""
        self.tools: Dict[str, BaseTool] = {}
        self.logger = logging.getLogger(__name__)
    
    def register(self, tool: BaseTool) -> None:
        """
        Register a tool.
        
        Args:
            tool: BaseTool instance
        """
        definition = tool.get_definition()
        self.tools[definition.name] = tool
        self.logger.info(f"Registered tool: {definition.name}")
    
    def get_tool(self, name: str) -> Optional[BaseTool]:
        """
        Get a tool by name.
        
        Args:
            name: Tool name
            
        Returns:
            BaseTool or None if not found
        """
        return self.tools.get(name)
    
    def list_tools(self) -> List[ToolDefinition]:
        """
        Get definitions of all registered tools.
        
        Used to populate LLM context with available tools.
        
        Returns:
            List of ToolDefinition objects
        """
        return [tool.get_definition() for tool in self.tools.values()]
    
    def get_tools_by_category(self, category: str) -> List[ToolDefinition]:
        """
        Get tools by category.
        
        Args:
            category: Tool category (e.g., "memory", "productivity")
            
        Returns:
            List of matching ToolDefinitions
        """
        return [
            tool.get_definition()
            for tool in self.tools.values()
            if tool.get_definition().category == category
        ]
    
    async def execute_tool(self, tool_name: str, **kwargs) -> str:
        """
        Execute a tool by name.
        
        Args:
            tool_name: Name of tool to execute
            **kwargs: Tool parameters
            
        Returns:
            str: Tool result
            
        Raises:
            ValueError: If tool not found
        """
        tool = self.get_tool(tool_name)
        if not tool:
            raise ValueError(f"Tool not found: {tool_name}")
        
        self.logger.info(f"Executing tool: {tool_name}")
        
        try:
            result = await tool.call(**kwargs)
            self.logger.debug(f"Tool succeeded: {tool_name}")
            return result
        except Exception as e:
            self.logger.error(f"Tool failed: {tool_name} - {e}")
            raise
