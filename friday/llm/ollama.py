"""
Ollama LLM Backend Implementation

This is the PRIMARY and ONLY LLM backend for FRIDAY in core logic.
Ollama provides a local HTTP API for running open-source models.

Supported models: llama2, mistral, qwen2, neural-chat, etc.
API docs: https://github.com/ollama/ollama/blob/main/docs/api.md
"""

import httpx
import logging
from typing import List, Optional
import asyncio

from friday.llm.base import BaseLLM, Message, LLMResponse
from friday.config import OllamaConfig


logger = logging.getLogger(__name__)


class OllamaLLM(BaseLLM):
    """
    Ollama local LLM implementation.
    
    Communicates with Ollama via HTTP API at localhost:11434.
    No cloud dependencies. All inference runs locally.
    """
    
    def __init__(self, config: OllamaConfig):
        """
        Initialize Ollama LLM backend.
        
        Args:
            config: OllamaConfig with base_url, model_name, etc.
        """
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.model_name = config.model_name
        self.logger = logging.getLogger(__name__)
        
        # HTTP client with reasonable timeouts
        self.client = httpx.AsyncClient(timeout=config.timeout_seconds)
    
    async def generate(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response from Ollama via /api/chat endpoint.
        
        Args:
            messages: List of Message objects (role, content pairs)
            max_tokens: Max tokens to generate (ignored by Ollama, for compatibility)
            temperature: Sampling temperature (0.0 to 2.0)
            system_prompt: Optional system prompt to prepend
            **kwargs: Additional parameters passed to Ollama (num_predict, etc.)
            
        Returns:
            LLMResponse with generated text and metadata
            
        Raises:
            RuntimeError: If Ollama is unreachable or returns an error
        """
        # Use config defaults if not provided
        if temperature is None:
            temperature = self.config.temperature
        
        # Build message list for Ollama API
        ollama_messages = []
        
        # Add system prompt if provided
        if system_prompt:
            ollama_messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        # Add conversation messages
        for msg in messages:
            ollama_messages.append({
                "role": msg.role,
                "content": msg.content
            })
        
        # Prepare request payload
        payload = {
            "model": self.model_name,
            "messages": ollama_messages,
            "stream": False,  # Keep simple: no streaming initially
            "options": {
                "temperature": temperature,
                # Add any additional Ollama-specific options
            }
        }
        
        # Allow caller to override specific options
        if "options" in kwargs:
            payload["options"].update(kwargs["options"])
        
        self.logger.debug(
            f"Calling Ollama {self.model_name} with {len(ollama_messages)} messages"
        )
        
        try:
            # Call Ollama /api/chat endpoint
            url = f"{self.base_url}/api/chat"
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            
            result = response.json()
            
            # Extract response from Ollama format
            generated_text = result.get("message", {}).get("content", "")
            
            # Estimate tokens (rough: ~4 chars per token)
            tokens_used = len(generated_text) // 4
            
            self.logger.debug(
                f"Ollama response: {len(generated_text)} chars, "
                f"finish_reason={result.get('done_reason', 'unknown')}"
            )
            
            return LLMResponse(
                text=generated_text,
                tokens_used=tokens_used,
                model=self.model_name,
                finish_reason=result.get("done_reason", "stop")
            )
        
        except httpx.HTTPError as e:
            self.logger.error(f"HTTP error calling Ollama: {e}")
            raise RuntimeError(
                f"Failed to call Ollama at {self.base_url}: {e}"
            )
        except (KeyError, ValueError) as e:
            self.logger.error(f"Error parsing Ollama response: {e}")
            raise RuntimeError(f"Invalid response from Ollama: {e}")
    
    async def is_available(self) -> bool:
        """
        Check if Ollama is reachable and the model is loaded.
        
        Returns:
            bool: True if Ollama is available, False otherwise
        """
        try:
            # Quick health check: GET /api/tags to list available models
            url = f"{self.base_url}/api/tags"
            response = await asyncio.wait_for(
                self.client.get(url),
                timeout=5.0
            )
            response.raise_for_status()
            
            # Check if our model is in the list
            data = response.json()
            models = [m.get("name", "").split(":")[0] for m in data.get("models", [])]
            
            is_available = self.model_name.split(":")[0] in models or any(
                self.model_name in m for m in models
            )
            
            if is_available:
                self.logger.info(f"Ollama available with model {self.model_name}")
            else:
                self.logger.warning(
                    f"Model {self.model_name} not found. Available: {models}"
                )
            
            return is_available
        
        except Exception as e:
            self.logger.warning(f"Ollama availability check failed: {e}")
            return False
    
    def get_model_name(self) -> str:
        """Get the model name being used."""
        return self.model_name
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit - cleanup HTTP client."""
        await self.client.aclose()
