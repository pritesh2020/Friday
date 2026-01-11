"""Audio module: STT, TTS, and VAD for speech processing.

Supports multiple platforms:
- Local: Faster-Whisper (STT), Piper (TTS)
- Cloud: ElevenLabs, Deepgram, OpenAI
"""

import logging
from typing import Union

from friday.audio.stt import SpeechToText
from friday.audio.tts import TextToSpeech
from friday.audio.vad import VoiceActivityDetector
from friday.config import FridayConfig, STTConfig, TTSConfig, APIKeysConfig

logger = logging.getLogger(__name__)


def create_stt(config: FridayConfig) -> Union[SpeechToText, "ElevenLabsSTT", "DeepgramSTT"]:
    """
    Factory function to create STT instance based on config.
    
    Args:
        config: FridayConfig with stt and api_keys settings
        
    Returns:
        STT instance for the configured platform
    """
    platform = config.stt.platform.lower()
    
    if platform == "local":
        logger.info("Using local STT (Faster-Whisper)")
        return SpeechToText(config.stt)
    
    elif platform == "elevenlabs":
        from friday.audio.elevenlabs_stt import ElevenLabsSTT
        logger.info("Using ElevenLabs STT")
        return ElevenLabsSTT(config.stt, config.api_keys)
    
    elif platform == "deepgram":
        from friday.audio.elevenlabs_stt import DeepgramSTT
        logger.info("Using Deepgram STT")
        return DeepgramSTT(config.stt, config.api_keys)
    
    else:
        logger.warning(f"Unknown STT platform '{platform}', falling back to local")
        return SpeechToText(config.stt)


def create_tts(config: FridayConfig) -> Union[TextToSpeech, "ElevenLabsTTS"]:
    """
    Factory function to create TTS instance based on config.
    
    Args:
        config: FridayConfig with tts and api_keys settings
        
    Returns:
        TTS instance for the configured platform
    """
    platform = config.tts.platform.lower()
    
    if platform == "local":
        logger.info("Using local TTS (Piper)")
        return TextToSpeech(config.tts)
    
    elif platform == "elevenlabs":
        from friday.audio.elevenlabs_tts import ElevenLabsTTS
        logger.info("Using ElevenLabs TTS")
        return ElevenLabsTTS(config.tts, config.api_keys)
    
    elif platform == "openai":
        # Future: OpenAI TTS implementation
        logger.warning("OpenAI TTS not implemented, falling back to local")
        return TextToSpeech(config.tts)
    
    else:
        logger.warning(f"Unknown TTS platform '{platform}', falling back to local")
        return TextToSpeech(config.tts)


__all__ = [
    "SpeechToText",
    "TextToSpeech",
    "VoiceActivityDetector",
    "create_stt",
    "create_tts",
]
