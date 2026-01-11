import logging
import numpy as np
from collections import deque
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """
    Robust energy-based Voice Activity Detector with:
    - Adaptive noise floor
    - Dynamic thresholding
    - Hangover logic
    - Energy smoothing
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        base_threshold: float = 0.015,
        noise_adapt_rate: float = 0.95,
        hangover_frames: int = 8,
        smoothing_window: int = 5,
        min_duration_seconds: float = 0.25,
    ):
        self.sample_rate = sample_rate
        self.base_threshold = base_threshold
        self.noise_adapt_rate = noise_adapt_rate
        self.hangover_frames = hangover_frames
        self.min_samples = int(min_duration_seconds * sample_rate)

        self.noise_floor = base_threshold
        self.energy_buffer = deque(maxlen=smoothing_window)
        self.hangover_counter = 0

    # --------------------------------------------------
    # Core Logic
    # --------------------------------------------------
    def _rms(self, audio: np.ndarray) -> float:
        return float(np.sqrt(np.mean(audio ** 2) + 1e-8))

    def _smoothed_energy(self, rms: float) -> float:
        self.energy_buffer.append(rms)
        return float(np.mean(self.energy_buffer))

    def _update_noise_floor(self, energy: float):
        if energy < self.noise_floor:
            self.noise_floor = (
                self.noise_adapt_rate * self.noise_floor
                + (1 - self.noise_adapt_rate) * energy
            )

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        if audio_chunk is None or len(audio_chunk) == 0:
            return False

        rms = self._rms(audio_chunk)
        energy = self._smoothed_energy(rms)

        self._update_noise_floor(energy)

        dynamic_threshold = max(
            self.base_threshold,
            self.noise_floor * 2.5
        )

        if energy > dynamic_threshold:
            self.hangover_counter = self.hangover_frames
            detected = True
        elif self.hangover_counter > 0:
            self.hangover_counter -= 1
            detected = True
        else:
            detected = False

        logger.debug(
            f"VAD rms={rms:.4f}, energy={energy:.4f}, "
            f"noise={self.noise_floor:.4f}, "
            f"threshold={dynamic_threshold:.4f}, speech={detected}"
        )

        return detected

    # --------------------------------------------------
    # Offline Segmentation
    # --------------------------------------------------
    def get_speech_segments(
        self,
        audio: np.ndarray,
        chunk_size: int = 512,
    ) -> List[Tuple[int, int]]:
        segments = []
        in_speech = False
        start = 0

        for i in range(0, len(audio), chunk_size):
            chunk = audio[i:i + chunk_size]

            if self.is_speech(chunk):
                if not in_speech:
                    start = i
                    in_speech = True
            else:
                if in_speech:
                    if i - start >= self.min_samples:
                        segments.append((start, i))
                    in_speech = False

        if in_speech and len(audio) - start >= self.min_samples:
            segments.append((start, len(audio)))

        return segments

    def extract_speech(
        self,
        audio: np.ndarray,
        segments: Optional[List[Tuple[int, int]]] = None,
        padding_samples: int = 0,
    ) -> np.ndarray:
        if segments is None:
            segments = self.get_speech_segments(audio)

        if not segments:
            return np.array([], dtype=np.float32)

        clips = []
        for start, end in segments:
            s = max(0, start - padding_samples)
            e = min(len(audio), end + padding_samples)
            clips.append(audio[s:e])

        return np.concatenate(clips).astype(np.float32)
