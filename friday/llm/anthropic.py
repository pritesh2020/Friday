"""
Anthropic LLM Implementation
Uses direct HTTP implementation to avoid adding extra dependencies.
"""

import os
import httpx
import logging
from typing import List, Optional, Any

from friday.llm.base import BaseLLM, Message, LLMResponse
from friday.config import LLMConfig

logger = logging.getLogger(__name__)


class AnthropicLLM(BaseLLM):
    """Anthropic LLM backend (Claude) using httpx."""

    def __init__(self, config: LLMConfig, api_key: Optional[str] = None):
        self.config = config
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = config.anthropic_model or "claude-3-haiku-20240307"
        self.base_url = "https://api.anthropic.com/v1"
        
        if not self.api_key:
            logger.warning("Anthropic API key not found. Set ANTHROPIC_API_KEY env var.")

    def get_model_name(self) -> str:
        return self.model

    async def is_available(self) -> bool:
        return bool(self.api_key)

    async def generate(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = 0.7,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        
        if not self.api_key:
            raise ValueError("Anthropic API key is missing")

        # Convert messages to Anthropic format
        formatted_messages = []
        
        # Anthropic separates system prompt
        # User/Assistant roles must alternate, starting with user.
        # We assume the list is correct, but basic normalization might be needed.
        for msg in messages:
            formatted_messages.append({"role": msg.role, "content": msg.content})

        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "max_tokens": max_tokens or 1024,
            "temperature": temperature,
        }
        
        if system_prompt:
            payload["system"] = system_prompt

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{self.base_url}/messages",
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()
                
                content_block = data["content"][0]
                text_content = content_block.get("text", "")
                
                usage = data.get("usage", {})
                total_tokens = (usage.get("input_tokens", 0) + 
                                usage.get("output_tokens", 0))
                finish_reason = data.get("stop_reason", "unknown")

                return LLMResponse(
                    text=text_content,
                    tokens_used=total_tokens,
                    model=self.model,
                    finish_reason=finish_reason
                )
                
        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise
