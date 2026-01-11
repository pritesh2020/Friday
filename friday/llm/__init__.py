"""LLM module: Abstract interfaces and implementations."""

from friday.llm.base import BaseLLM, Message, LLMResponse, HybridLLM
from friday.llm.ollama import OllamaLLM

__all__ = [
    "BaseLLM",
    "Message",
    "LLMResponse",
    "HybridLLM",
    "OllamaLLM",
]
