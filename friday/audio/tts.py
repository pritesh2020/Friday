"""
Text-to-Speech (TTS) Module

Local speech synthesis using Piper TTS.
No cloud TTS services. All synthesis on-device.
Optimized for speed and naturalness.
"""

import logging
import asyncio
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from friday.config import TTSConfig


logger = logging.getLogger(__name__)


class TextToSpeech:
    """
    Local TTS using Piper for fast, natural-sounding speech synthesis.
    
    Piper is a lightweight TTS system with:
    - Fast inference (real-time or better)
    - High-quality synthesis
    - No internet required
    - Support for multiple voices and languages
    """
    
    def __init__(self, config: TTSConfig):
        """
        Initialize Piper TTS model.
        
        Args:
            config: TTSConfig with model_name, speaker_id, etc.
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Lazy import to avoid hard dependency issues
        try:
            import piper
            self.piper = piper
        except ImportError:
            raise RuntimeError(
                "piper-tts not installed. "
                "Install with: pip install piper-tts"
            )
        
        # Load voice model
        self.logger.info(f"Loading Piper voice model: {config.model_name}")
        
        try:
            # Piper voice models are loaded dynamically
            # Model will be loaded on first synthesis for lazy loading
            self.model_name = config.model_name
            self.synthesizer = None
            self.logger.info("Piper TTS initialized (lazy loading)")
        except Exception as e:
            self.logger.error(f"Failed to initialize Piper: {e}")
            raise RuntimeError(f"Piper TTS initialization failed: {e}")
        
        # Thread pool for blocking TTS
        self.executor = ThreadPoolExecutor(max_workers=1)
    
    async def synthesize(
        self,
        text: str,
        sample_rate: int = 22050,
        speaker_id: Optional[int] = None,
    ) -> np.ndarray:
        """
        Synthesize text to speech audio.
        
        Args:
            text: Text to synthesize
            sample_rate: Desired output sample rate (default 22050 Hz)
            speaker_id: Optional speaker ID for multi-speaker models
            
        Returns:
            np.ndarray: Audio samples (float32, normalized -1 to 1)
            
        Raises:
            ValueError: If text is empty
        """
        if not text or not text.strip():
            raise ValueError("Text is empty")
        
        if speaker_id is None:
            speaker_id = self.config.speaker_id
        
        self.logger.debug(
            f"Synthesizing: {len(text)} chars, speaker_id: {speaker_id}"
        )
        
        try:
            # Run blocking synthesis in executor
            audio_bytes = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self._synthesize_sync,
                text,
                speaker_id
            )
            
            # Convert bytes to numpy array (int16 format from Piper)
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            
            # Convert to float32 normalized (-1 to 1)
            audio_array = audio_int16.astype(np.float32) / 32768.0
            
            # Resample if needed
            if sample_rate != 22050:
                audio_array = self._resample(audio_array, 22050, sample_rate)
            
            self.logger.debug(
                f"Synthesis complete: {len(audio_array)} samples "
                f"({len(audio_array) / sample_rate:.1f}s)"
            )
            
            return audio_array
        
        except Exception as e:
            self.logger.error(f"Synthesis failed: {e}")
            raise RuntimeError(f"TTS synthesis failed: {e}")
    
    def _synthesize_sync(self, text: str, speaker_id: int) -> bytes:
        """
        Synchronous synthesis (runs in executor).
        
        Args:
            text: Text to synthesize
            speaker_id: Speaker ID
            
        Returns:
            Audio bytes (int16 PCM format)
        """
        try:
            from piper.voice import PiperVoice
            from pathlib import Path
            import os
            
            # Lazy load voice model on first use
            if self.synthesizer is None:
                self.logger.debug(f"Loading Piper voice: {self.model_name}")
                
                # Try to load from local files first (base folder)
                base_path = Path(__file__).parent.parent.parent
                model_file = base_path / f"{self.model_name}.onnx"
                config_file = base_path / f"{self.model_name}.onnx.json"
                
                if model_file.exists() and config_file.exists():
                    self.logger.debug(f"Loading from local files: {base_path}")
                    # Set PIPER_HOME so it can find the model
                    os.environ["PIPER_HOME"] = str(base_path)
                    self.synthesizer = PiperVoice.load(str(model_file))
                else:
                    # Fall back to model registry (will download if needed)
                    self.logger.debug(f"Loading from registry: {self.model_name}")
                    self.synthesizer = PiperVoice.load(self.model_name)
            
            # Synthesize speech using streaming API
            audio_chunks = []
            
            for chunk in self.synthesizer.synthesize(text):
                # Chunk has: sample_rate, sample_width, sample_channels, audio_int16_bytes
                audio_chunks.append(chunk.audio_int16_bytes)
            
            if audio_chunks:
                return b"".join(audio_chunks)
            else:
                self.logger.warning("No audio generated from synthesis")
                return b""
        
        except Exception as e:
            self.logger.error(f"Piper synthesis error: {e}")
            raise
    
    def _resample(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int
    ) -> np.ndarray:
        """
        Resample audio to different sample rate.
        
        Args:
            audio: Audio samples
            orig_sr: Original sample rate
            target_sr: Target sample rate
            
        Returns:
            Resampled audio
        """
        if orig_sr == target_sr:
            return audio
        
        try:
            import librosa
            return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
        except ImportError:
            self.logger.warning("librosa not installed, skipping resample")
            return audio
    
    async def close(self):
        """Cleanup resources."""
        self.executor.shutdown(wait=True)
