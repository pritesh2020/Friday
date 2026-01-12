"""
OpenAI LLM Implementation
Uses direct HTTP implementation to avoid adding extra dependencies.
"""

import os
import httpx
import logging
from typing import List, Optional, Any

from friday.llm.base import BaseLLM, Message, LLMResponse
from friday.config import OllamaConfig  # Not used but consistent
from friday.config import LLMConfig

logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """OpenAI LLM backend using httpx."""

    def __init__(self, config: LLMConfig, api_key: Optional[str] = None):
        self.config = config
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = config.openai_model or "gpt-4o-mini"
        self.base_url = "https://api.openai.com/v1"
        
        if not self.api_key:
            logger.warning("OpenAI API key not found. Set OPENAI_API_KEY env var.")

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
            raise ValueError("OpenAI API key is missing")

        # Convert messages to OpenAI format
        formatted_messages = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
            
        for msg in messages:
            formatted_messages.append({"role": msg.role, "content": msg.content})

        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()
                
                choice = data["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice.get("finish_reason", "unknown")
                usage = data.get("usage", {})
                total_tokens = usage.get("total_tokens", 0)

                return LLMResponse(
                    text=content,
                    tokens_used=total_tokens,
                    model=self.model,
                    finish_reason=finish_reason
                )
                
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
