"""
LLM Base Interface

Abstract interface for LLM backends. This design allows:
- Ollama as primary local implementation
- Cloud fallbacks (OpenAI, Anthropic, etc.) as optional extensions
- Easy swapping of LLM backends without changing core agent logic
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A single message in a conversation."""
    role: str  # "user", "assistant", "system"
    content: str


@dataclass
class LLMResponse:
    """Response from an LLM call."""
    text: str
    tokens_used: int
    model: str
    finish_reason: str  # "stop", "length", etc.


class BaseLLM(ABC):
    """
    Abstract base class for LLM implementations.
    
    All LLM backends must implement this interface. This ensures:
    1. Consistent API across different LLM providers
    2. Easy swapping between local (Ollama) and cloud implementations
    3. Clear extension points for tool use, streaming, etc.
    """
    
    @abstractmethod
    async def generate(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a response from the LLM.
        
        Args:
            messages: List of Message objects (conversation history)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 2.0)
            system_prompt: System prompt to prepend to messages
            **kwargs: Backend-specific parameters
            
        Returns:
            LLMResponse object containing the generated text and metadata
        """
        pass
    
    @abstractmethod
    async def is_available(self) -> bool:
        """
        Check if the LLM backend is available and ready.
        
        Returns:
            bool: True if the backend is reachable and functional
        """
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """
        Get the name of the model being used.
        
        Returns:
            str: Model identifier
        """
        pass


class HybridLLM(BaseLLM):
    """
    Hybrid LLM implementation that tries primary backend, falls back to secondary.
    
    FUTURE EXTENSION: This enables fallback behavior when Ollama is unavailable.
    Example: Try local Ollama first, fall back to cloud API (OpenAI, Anthropic) if needed.
    
    Currently: Acts as a wrapper around a single primary LLM.
    """
    
    def __init__(self, primary: BaseLLM, secondary: Optional[BaseLLM] = None):
        """
        Initialize hybrid LLM with primary and optional secondary backend.
        
        Args:
            primary: Primary LLM backend (e.g., Ollama)
            secondary: Secondary LLM backend for fallback (e.g., OpenAI) - NOT YET IMPLEMENTED
        """
        self.primary = primary
        self.secondary = secondary
        self.logger = logging.getLogger(__name__)
    
    async def generate(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response, trying primary backend first.
        
        TODO: If primary fails and secondary is configured, try secondary backend.
        This is the extension point for cloud fallback (e.g., when Ollama is offline).
        """
        try:
            self.logger.debug(f"Attempting generation with primary LLM ({self.primary.get_model_name()})")
            return await self.primary.generate(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
                **kwargs
            )
        except Exception as e:
            self.logger.error(f"Primary LLM failed: {e}")
            
            if self.secondary:
                # TODO: FALLBACK IMPLEMENTATION
                # self.logger.info("Attempting secondary LLM backend (cloud)")
                # return await self.secondary.generate(...)
                pass
            
            raise RuntimeError(f"All LLM backends exhausted. Error: {e}")
    
    async def is_available(self) -> bool:
        """Check if primary backend is available."""
        return await self.primary.is_available()
    
    def get_model_name(self) -> str:
        """Get model name from primary backend."""
        return self.primary.get_model_name()
