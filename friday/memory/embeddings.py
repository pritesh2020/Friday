"""
Embeddings module using Ollama's nomic-embed-text model.

Provides local embeddings without cloud dependencies.
"""

import logging
import httpx
import asyncio
from typing import List, Optional

logger = logging.getLogger(__name__)


class OllamaEmbeddings:
    """
    Embeddings via Ollama using nomic-embed-text model.
    
    Usage:
        embedder = OllamaEmbeddings()
        vector = await embedder.embed("Hello world")
        vectors = await embedder.embed_batch(["Hello", "World"])
    """
    
    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ):
        """
        Initialize embeddings client.
        
        Args:
            model: Ollama embedding model name
            base_url: Ollama API base URL
            timeout: Request timeout in seconds
        """
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._dimension: Optional[int] = None
        self._client: Optional[httpx.AsyncClient] = None
        
        logger.info(f"OllamaEmbeddings initialized: model={model}, url={base_url}")

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client
    
    async def embed(self, text: str) -> List[float]:
        """
        Embed a single text string.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats (embedding vector)
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")
        
        url = f"{self.base_url}/api/embeddings"
        payload = {
            "model": self.model,
            "prompt": text.strip(),
        }
        
        try:
            client = self._get_client()
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            
            embedding = data.get("embedding", [])
            
            if not embedding:
                raise ValueError(f"Empty embedding returned for text: {text[:50]}...")
            
            # Cache dimension on first successful call
            if self._dimension is None:
                self._dimension = len(embedding)
                logger.debug(f"Embedding dimension: {self._dimension}")
            
            return embedding
        
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama embeddings HTTP error: {e}")
            raise
        except Exception as e:
            logger.error(f"Ollama embeddings error: {e}")
            raise
    
    async def embed_batch(self, texts: List[str], max_concurrency: int = 4) -> List[List[float]]:
        """
        Embed multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        # Ollama doesn't have a native batch endpoint; we can parallelize lightly.
        cleaned = [t.strip() if t else "" for t in texts]
        first_non_empty = next((t for t in cleaned if t), None)

        if first_non_empty is None:
            return []

        # Ensure we know dimension (and also warm up the model)
        if self._dimension is None:
            await self.embed(first_non_empty)

        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _embed_one(t: str) -> List[float]:
            if not t:
                return [0.0] * (self._dimension or 0)
            async with sem:
                return await self.embed(t)

        return await asyncio.gather(*[_embed_one(t) for t in cleaned])
    
    @property
    def dimension(self) -> Optional[int]:
        """Return embedding dimension (None if not yet determined)."""
        return self._dimension
    
    async def ensure_model(self) -> bool:
        """
        Check if the embedding model is available, pull if not.
        
        Returns:
            True if model is available
        """
        try:
            # Try a test embedding
            await self.embed("test")
            return True
        except Exception as e:
            logger.warning(f"Embedding model check failed: {e}")
            logger.info(f"Attempting to pull model: {self.model}")
            
            try:
                url = f"{self.base_url}/api/pull"
                payload = {"name": self.model}
                
                async with httpx.AsyncClient(timeout=300) as client:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                
                logger.info(f"Model {self.model} pulled successfully")
                return True
            except Exception as pull_error:
                logger.error(f"Failed to pull model: {pull_error}")
                return False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


# Convenience function
async def get_embedding(text: str, model: str = "nomic-embed-text") -> List[float]:
    """
    Get embedding for a single text using default settings.
    
    Args:
        text: Text to embed
        model: Ollama model name
        
    Returns:
        Embedding vector
    """
    embedder = OllamaEmbeddings(model=model)
    return await embedder.embed(text)
