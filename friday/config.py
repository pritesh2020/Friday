"""
FRIDAY Configuration Module

Centralized configuration for the local-first voice AI agent.
All settings can be overridden via environment variables.

Supports multiple platforms:
- STT: local (whisper), elevenlabs, deepgram
- TTS: local (piper), elevenlabs, openai
- LLM: ollama, openai, anthropic
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Load .env file if it exists
from dotenv import load_dotenv
load_dotenv()


def _get_env(key: str, default):
    """Helper to get env var with proper type conversion."""
    value = os.getenv(key)
    if value is None:
        return default
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


@dataclass
class APIKeysConfig:
    """API keys for cloud services (loaded from environment)."""
    elevenlabs: Optional[str] = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY"))
    openai: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic: Optional[str] = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    deepgram: Optional[str] = field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY"))


@dataclass
class OllamaConfig:
    """Configuration for Ollama LLM backend."""
    base_url: str = field(default_factory=lambda: _get_env("OLLAMA_BASE_URL", "http://localhost:11434"))
    model_name: str = field(default_factory=lambda: _get_env("OLLAMA_MODEL", "llama3.2:3b"))
    temperature: float = field(default_factory=lambda: _get_env("OLLAMA_TEMPERATURE", 0.7))
    context_window: int = field(default_factory=lambda: _get_env("OLLAMA_CONTEXT_WINDOW", 2048))
    timeout_seconds: int = field(default_factory=lambda: _get_env("OLLAMA_TIMEOUT", 60))


@dataclass
class STTConfig:
    """Configuration for Speech-to-Text processing."""
    # Platform: "local" (whisper), "elevenlabs", "deepgram"
    platform: str = field(default_factory=lambda: _get_env("STT_PLATFORM", "local"))
    
    # Local (faster-whisper) settings
    model_size: str = field(default_factory=lambda: _get_env("STT_MODEL_SIZE", "base"))
    device: str = field(default_factory=lambda: _get_env("STT_DEVICE", "cpu"))
    language: str = field(default_factory=lambda: _get_env("STT_LANGUAGE", "en"))
    beam_size: int = field(default_factory=lambda: _get_env("STT_BEAM_SIZE", 5))
    temperature: float = field(default_factory=lambda: _get_env("STT_TEMPERATURE", 0.0))
    
    # ElevenLabs STT settings
    elevenlabs_model: str = field(default_factory=lambda: _get_env("ELEVENLABS_STT_MODEL", "scribe_v1"))
    
    @property
    def model(self) -> str:
        """Get current model name based on platform."""
        if self.platform == "elevenlabs":
            return self.elevenlabs_model
        elif self.platform == "deepgram":
            return "nova-2"
        else:  # local
            return f"whisper-{self.model_size}"


@dataclass
class TTSConfig:
    """Configuration for Text-to-Speech synthesis."""
    # Platform: "local" (piper), "elevenlabs", "openai"
    platform: str = field(default_factory=lambda: _get_env("TTS_PLATFORM", "local"))
    
    # Local (Piper) settings
    model_name: str = field(default_factory=lambda: _get_env("TTS_MODEL", "en_US-lessac-medium"))
    speaker_id: int = field(default_factory=lambda: _get_env("TTS_SPEAKER_ID", 0))
    noise_scale: float = field(default_factory=lambda: _get_env("TTS_NOISE_SCALE", 0.667))
    length_scale: float = field(default_factory=lambda: _get_env("TTS_LENGTH_SCALE", 1.0))
    
    # ElevenLabs TTS settings
    elevenlabs_voice_id: str = field(default_factory=lambda: _get_env("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"))  # Rachel
    elevenlabs_model: str = field(default_factory=lambda: _get_env("ELEVENLABS_TTS_MODEL", "eleven_turbo_v2_5"))
    elevenlabs_stability: float = field(default_factory=lambda: _get_env("ELEVENLABS_STABILITY", 0.5))
    elevenlabs_similarity: float = field(default_factory=lambda: _get_env("ELEVENLABS_SIMILARITY", 0.75))
    
    # OpenAI TTS settings
    openai_voice: str = field(default_factory=lambda: _get_env("OPENAI_TTS_VOICE", "nova"))
    openai_model: str = field(default_factory=lambda: _get_env("OPENAI_TTS_MODEL", "tts-1"))
    
    @property
    def model(self) -> str:
        """Get current model name based on platform."""
        if self.platform == "elevenlabs":
            return self.elevenlabs_model
        elif self.platform == "openai":
            return self.openai_model
        else:  # local
            return f"piper-{self.model_name}"


@dataclass
class LLMConfig:
    """Configuration for LLM backend selection."""
    # Platform: "ollama", "openai", "anthropic"
    platform: str = field(default_factory=lambda: _get_env("LLM_PLATFORM", "ollama"))
    
    # OpenAI settings
    openai_model: str = field(default_factory=lambda: _get_env("OPENAI_MODEL", "gpt-4o-mini"))
    
    # Anthropic settings
    anthropic_model: str = field(default_factory=lambda: _get_env("ANTHROPIC_MODEL", "claude-3-haiku-20240307"))
    
    # Ollama model (from OllamaConfig, but also here for convenience)
    ollama_model: str = field(default_factory=lambda: _get_env("OLLAMA_MODEL", "llama3.2:3b"))
    
    @property
    def model(self) -> str:
        """Get current model name based on platform."""
        if self.platform == "openai":
            return self.openai_model
        elif self.platform == "anthropic":
            return self.anthropic_model
        else:  # ollama
            return self.ollama_model


@dataclass
class LiveKitConfig:
    """Configuration for LiveKit transport."""
    url: str = field(default_factory=lambda: _get_env("LIVEKIT_URL", "ws://localhost:7880"))
    api_key: str = field(default_factory=lambda: _get_env("LIVEKIT_API_KEY", "devkey"))
    api_secret: str = field(default_factory=lambda: _get_env("LIVEKIT_API_SECRET", "secret"))
    auto_subscribe: bool = True
    auto_publish: bool = True


@dataclass
class MemoryConfig:
    """Configuration for session and long-term memory."""
    # Session memory: max tokens before summarization
    session_max_tokens: int = field(default_factory=lambda: _get_env("SESSION_MAX_TOKENS", 4096))
    
    # Long-term memory: vector DB settings
    long_term_db_path: str = field(
        default_factory=lambda: _get_env(
            "LONG_TERM_DB_PATH",
            str(Path(__file__).parent.parent / "data" / "memories.db")
        )
    )
    vector_dim: int = field(default_factory=lambda: _get_env("VECTOR_DIM", 768))  # nomic-embed-text dimension
    top_k_retrieve: int = field(default_factory=lambda: _get_env("TOP_K_RETRIEVE", 4))


@dataclass
class VectorConfig:
    """Configuration for vector store (Chroma + nomic-embed-text)."""
    enabled: bool = field(default_factory=lambda: _get_env("VECTOR_ENABLED", "true").lower() == "true")
    chroma_path: str = field(
        default_factory=lambda: _get_env(
            "CHROMA_PATH",
            str(Path.home() / ".friday" / "vector" / "chroma_db")
        )
    )
    embedding_model: str = field(default_factory=lambda: _get_env("EMBEDDING_MODEL", "nomic-embed-text"))
    collection_name: str = field(default_factory=lambda: _get_env("VECTOR_COLLECTION", "friday_memory"))
    top_k: int = field(default_factory=lambda: _get_env("VECTOR_TOP_K", 4))


@dataclass
class LoggingConfig:
    """Configuration for logging throughout the system."""
    level: str = field(default_factory=lambda: _get_env("LOG_LEVEL", "INFO"))
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


@dataclass
class FridayConfig:
    """Master configuration object for the FRIDAY agent."""
    api_keys: APIKeysConfig = field(default_factory=APIKeysConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    livekit: LiveKitConfig = field(default_factory=LiveKitConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    vector: VectorConfig = field(default_factory=VectorConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    # Agent behavior settings
    max_response_length: int = field(default_factory=lambda: _get_env("MAX_RESPONSE_LENGTH", 500))
    enable_long_term_memory: bool = field(default_factory=lambda: _get_env("ENABLE_LONG_TERM_MEMORY", "true").lower() == "true")
    enable_tools: bool = field(default_factory=lambda: _get_env("ENABLE_TOOLS", "true").lower() == "true")
    
    # Agent graph settings
    max_tool_iterations: int = field(default_factory=lambda: _get_env("MAX_TOOL_ITERATIONS", 3))
    agent_timeout_seconds: int = field(default_factory=lambda: _get_env("AGENT_TIMEOUT", 30))


def get_config() -> FridayConfig:
    """
    Get the global FRIDAY configuration.
    
    Returns:
        FridayConfig: Master configuration object
    """
    return FridayConfig()


def setup_logging(config: FridayConfig) -> logging.Logger:
    """
    Configure logging for the entire application.
    
    Args:
        config: FridayConfig object
        
    Returns:
        logging.Logger: Configured logger
    """
    logging.basicConfig(
        level=getattr(logging, config.logging.level.upper()),
        format=config.logging.format
    )
    return logging.getLogger("friday")
