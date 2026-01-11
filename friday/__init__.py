"""
FRIDAY - Local-First Voice AI Agent

A real-time voice assistant built with LiveKit Agents, Ollama LLM,
and local speech processing. No cloud dependencies.
"""

__version__ = "0.1.0"
__author__ = "FRIDAY Team"

from friday.config import get_config, setup_logging, FridayConfig
from friday.agent import FridayAgent

__all__ = [
    "FridayAgent",
    "get_config",
    "setup_logging",
    "FridayConfig",
]
