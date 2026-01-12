"""LLM module: Abstract interfaces and implementations."""

import logging
from typing import Optional

from friday.llm.base import BaseLLM, Message, LLMResponse, HybridLLM
from friday.llm.ollama import OllamaLLM
from friday.llm.openai import OpenAILLM
from friday.llm.anthropic import AnthropicLLM
from friday.config import FridayConfig

logger = logging.getLogger(__name__)

__all__ = [
    "BaseLLM",
    "Message",
    "LLMResponse",
    "HybridLLM",
    "OllamaLLM",
    "OpenAILLM",
    "AnthropicLLM",
    "create_llm",
]


def create_llm(config: FridayConfig) -> BaseLLM:
    """
    Factory to create the configured LLM backend.
    
    Args:
        config: Full FridayConfig object
        
    Returns:
        Configured BaseLLM instance (Ollama, OpenAI, or Anthropic)
    """
    platform = config.llm.platform.lower()
    
    if platform == "openai":
        logger.info(f"Creating OpenAI LLM (model={config.llm.openai_model})")
        return OpenAILLM(config.llm, api_key=config.api_keys.openai)
        
    elif platform == "anthropic":
        logger.info(f"Creating Anthropic LLM (model={config.llm.anthropic_model})")
        return AnthropicLLM(config.llm, api_key=config.api_keys.anthropic)
        
    else:
        # Default to Ollama
        if platform != "ollama":
            logger.warning(f"Unknown LLM platform '{platform}', using Ollama")
            
        logger.info(f"Creating Ollama LLM (model={config.ollama.model_name})")
        return OllamaLLM(config.ollama)

