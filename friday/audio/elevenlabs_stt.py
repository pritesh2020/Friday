"""
ElevenLabs STT Module (Optimized)

Fast, reliable cloud Speech-to-Text using ElevenLabs Scribe API.
Designed for real-time assistants (Jarvis / Friday style).
"""

import logging
import asyncio
import io
import wave
import numpy as np
import httpx

from friday.config import STTConfig, APIKeysConfig

logger = logging.getLogger(__name__)


def numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Fast numpy → WAV (mono, 16-bit PCM)."""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = np.clip(audio, -1.0, 1.0)
    pcm16 = (audio * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16.tobytes())

    return buffer.getvalue()


class ElevenLabsSTT:
    """
    ElevenLabs Speech-to-Text (Scribe).

    Optimized for:
    - Low latency
    - High reliability
    - Assistant-style usage
    """

    ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"

    def __init__(self, config: STTConfig, api_keys: APIKeysConfig):
        self.api_key = api_keys.elevenlabs
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY missing")

        self.model_id = config.elevenlabs_model or "scribe_v1"
        self.language = config.language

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
            "ElevenLabs STT initialized | model=%s | lang=%s",
            self.model_id,
            self.language,
        )

    async def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        retries: int = 2,
    ) -> str:
        """
        Transcribe audio using ElevenLabs Scribe.

        Args:
            audio: float32 numpy array (-1.0 to 1.0)
            sample_rate: audio sample rate
            retries: retry attempts on failure

        Returns:
            Transcribed text
        """
        wav_bytes = numpy_to_wav_bytes(audio, sample_rate)

        headers = {
            "xi-api-key": self.api_key,
        }

        files = {
            "file": ("audio.wav", wav_bytes, "audio/wav"),
        }

        data = {
            "model_id": self.model_id,
        }

        if self.language:
            data["language_code"] = self.language

        for attempt in range(retries + 1):
            try:
                response = await self.client.post(
                    self.ENDPOINT,
                    headers=headers,
                    files=files,
                    data=data,
                )
                response.raise_for_status()

                text = response.json().get("text", "").strip()
                return text

            except httpx.HTTPError as e:
                if attempt >= retries:
                    logger.error("ElevenLabs STT failed: %s", e)
                    raise

                # Exponential backoff
                await asyncio.sleep(0.5 * (2 ** attempt))

    async def close(self):
        """Close HTTP resources."""
        await self.client.aclose()
