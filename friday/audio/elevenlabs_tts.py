"""
ElevenLabs TTS Module (Optimized)

High-quality, low-latency cloud Text-to-Speech.
Designed for real-time assistants (Jarvis / Friday).
"""

import logging
import asyncio
import io
import wave
import numpy as np
import httpx

from friday.config import TTSConfig, APIKeysConfig

logger = logging.getLogger(__name__)


def wav_bytes_to_numpy(wav_bytes: bytes) -> np.ndarray:
    """Convert WAV PCM bytes → float32 numpy array."""
    buffer = io.BytesIO(wav_bytes)
    with wave.open(buffer, "rb") as wav:
        frames = wav.readframes(wav.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        audio /= 32768.0
    return audio

def pcm_bytes_to_numpy(pcm_bytes: bytes) -> np.ndarray:
        audio = np.frombuffer(pcm_bytes, dtype=np.int16)
        return audio.astype(np.float32) / 32768.0

class ElevenLabsTTS:
    """
    ElevenLabs Text-to-Speech (Optimized).

    Features:
    - Low latency
    - Stable connections
    - Natural voices
    - Assistant-friendly
    """

    BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"

    def __init__(self, config: TTSConfig, api_keys: APIKeysConfig):
        self.api_key = api_keys.elevenlabs
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY missing")

        self.voice_id = config.elevenlabs_voice_id
        self.model_id = config.elevenlabs_model or "eleven_multilingual_v2"

        self.voice_settings = {
            "stability": config.elevenlabs_stability,
            "similarity_boost": config.elevenlabs_similarity,
            "style": getattr(config, "elevenlabs_style", 0.7),
            "use_speaker_boost": True,
        }

        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=5.0,
                read=60.0,
                write=10.0,
                pool=5.0,
            ),
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
            ),
        )

        logger.info(
            "ElevenLabs TTS initialized | voice=%s | model=%s",
            self.voice_id,
            self.model_id,
        )
    

    async def synthesize(self, text: str, retries: int = 2) -> np.ndarray:
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/"
            f"{self.voice_id}?output_format=pcm_22050"
        )

        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": self.voice_settings,
        }

        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        for attempt in range(retries + 1):
            try:
                response = await self.client.post(
                    url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()

                return pcm_bytes_to_numpy(response.content)

            except Exception as e:
                if attempt >= retries:
                    raise
                await asyncio.sleep(0.3 * (2 ** attempt))

    async def get_voices(self) -> list[dict]:
        """Fetch available voices."""
        response = await self.client.get(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": self.api_key},
        )
        response.raise_for_status()

        return [
            {"voice_id": v["voice_id"], "name": v["name"]}
            for v in response.json().get("voices", [])
        ]

    async def close(self):
        await self.client.aclose()
