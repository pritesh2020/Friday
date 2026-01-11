"""
Speech-to-Text (STT) Module

Local speech recognition using faster-whisper.
No cloud STT services. All processing on-device.
"""

import logging
from typing import Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from friday.config import STTConfig


logger = logging.getLogger(__name__)


class SpeechToText:
    """
    Local STT using faster-whisper for real-time speech recognition.
    
    faster-whisper is a fast and accurate Whisper implementation with:
    - CTransformers backend for inference
    - Support for GPU acceleration
    - Reduced memory footprint compared to original Whisper
    """
    
    def __init__(self, config: STTConfig):
        """
        Initialize faster-whisper model.
        
        Args:
            config: STTConfig with model_size, device, language, etc.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Lazy import to avoid hard dependency issues
        try:
            from faster_whisper import WhisperModel
            self.WhisperModel = WhisperModel
        except ImportError:
            raise RuntimeError(
                "faster_whisper not installed. "
                "Install with: pip install faster-whisper"
            )
        
        # Load model on initialization
        # Use same config as test_stt: cpu + int8 for compatibility
        device = "cpu"
        compute_type = "int8"
        
        self.logger.info(
            f"Loading Whisper model: {config.model_size} "
            f"(device: {device}, compute_type: {compute_type})"
        )
        
        self.model = WhisperModel(
            model_size_or_path=config.model_size,
            device=device,
            compute_type=compute_type,
        )
        
        # Thread pool for blocking transcription
        self.executor = ThreadPoolExecutor(max_workers=1)
    
    async def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        language: Optional[str] = None,
    ) -> str:
        """
        Transcribe audio to text.
        
        Args:
            audio_data: Audio samples as numpy array (float32, normalized -1 to 1)
            sample_rate: Sample rate of audio data (default 16000 Hz)
            language: Language code (e.g., "en", "es"). Uses config default if None.
            
        Returns:
            str: Transcribed text
            
        Raises:
            ValueError: If audio data is invalid
        """
        if audio_data is None or len(audio_data) == 0:
            raise ValueError("Audio data is empty")
        
        if language is None:
            language = self.config.language
        
        self.logger.debug(
            f"Transcribing audio: {len(audio_data)} samples, "
            f"language: {language}"
        )
        
        try:
            # Run blocking transcription in executor (non-blocking)
            segments, info = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self._transcribe_sync,
                audio_data,
                sample_rate,
                language
            )
            
            # Combine segments into single text
            text = " ".join([segment.text for segment in segments])
            
            self.logger.debug(
                f"Transcription complete: {len(text)} chars, "
                f"detected_lang: {info.language}"
            )
            
            return text.strip()
        
        except Exception as e:
            self.logger.error(f"Transcription failed: {e}")
            raise RuntimeError(f"STT transcription failed: {e}")
    
    def _transcribe_sync(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        language: str
    ):
        """
        Synchronous transcription (runs in executor).
        
        Args:
            audio_data: Audio samples
            sample_rate: Sample rate
            language: Language code
            
        Returns:
            Tuple of (segments, info) from faster_whisper
        """
        segments, info = self.model.transcribe(
            audio=audio_data,
            language=language,
            beam_size=self.config.beam_size,
            temperature=self.config.temperature,
            vad_filter=True,  # Voice Activity Detection
        )
        
        # Convert generator to list (needed to return from executor)
        return list(segments), info
    
    async def close(self):
        """Cleanup resources."""
        self.executor.shutdown(wait=True)
