"""
FRIDAY Local Runner with TurnController + Barge-in

Phase 3b: TurnController integration (state management)
Phase 4: Non-blocking playback with barge-in

STT → Agent Graph → TTS (interruptible)
"""

import asyncio
import logging
import numpy as np
import os
from pathlib import Path
import sys
import time
import threading

sys.path.insert(0, str(Path(__file__).parent))

from friday.config import get_config, setup_logging
from friday.audio import VoiceActivityDetector, create_stt, create_tts
from friday.agent_graph import FridayAgentGraph
from friday.tools.generic_tools import TOOL_DESCRIPTIONS
from friday.interaction import TurnController, TurnState, TurnConfig

# ============================================================================
# Constants
# ============================================================================
MAX_UTTERANCE_SECONDS = 10.0
STT_TIMEOUT = 15
LLM_TIMEOUT = 30
TTS_TIMEOUT = 20

# Voice UX tuning
SILENCE_END_SECONDS = 0.4
TTS_SAMPLE_RATE = 22050
TTS_MAX_CHARS = 350
MIC_SAMPLE_RATE = 16000
MIC_CHUNK = 512

# Barge-in tuning
BARGE_IN_ENABLED = os.getenv("BARGE_IN_ENABLED", "true").lower() in ("true", "1", "yes", "y")
BARGE_IN_SPEECH_MS = 300  # require this much sustained speech to interrupt
BARGE_IN_ENERGY_THRESHOLD = 0.04  # minimum RMS energy to count as speech (filters noise)


def _is_likely_speech(frame: np.ndarray, sample_rate: int = MIC_SAMPLE_RATE) -> bool:
    """
    Check if audio frame is likely human speech vs notification/tone/noise.
    
    Uses:
    - Zero-crossing rate (speech: 50-150 Hz range, tones: very low, noise: very high)
    - Spectral variance (speech has varied spectrum, tones are narrow)
    - Attack detection (sudden spikes are not speech)
    
    Returns True if frame looks like speech.
    """
    if len(frame) < 256:
        return True  # Too short to analyze
    
    # 1. Zero-crossing rate - speech typically 50-150 per frame
    zero_crossings = np.sum(np.abs(np.diff(np.signbit(frame))))
    zcr_per_sec = zero_crossings * (sample_rate / len(frame))
    
    # Tones have very low ZCR (<1000), noise has very high ZCR (>5000)
    # Speech is typically in 1000-4000 range
    if zcr_per_sec < 800 or zcr_per_sec > 6000:
        return False
    
    # 2. Check for tonal content (notifications are often pure tones)
    # Use simple FFT to check spectral concentration
    fft = np.abs(np.fft.rfft(frame))
    if len(fft) > 10:
        # Spectral flatness: geometric mean / arithmetic mean
        # Low = tonal (peaked), High = noisy (flat)
        fft_nonzero = fft[fft > 1e-10]
        if len(fft_nonzero) > 0:
            geo_mean = np.exp(np.mean(np.log(fft_nonzero + 1e-10)))
            arith_mean = np.mean(fft_nonzero)
            spectral_flatness = geo_mean / (arith_mean + 1e-10)
            
            # Very tonal sounds (notifications) have flatness < 0.1
            # Speech is typically 0.1-0.5
            if spectral_flatness < 0.05:
                return False
    
    # 3. Attack detection - sudden sharp sounds aren't speech
    # Check if energy rises very sharply at the start
    quarter = len(frame) // 4
    if quarter > 0:
        first_quarter_energy = np.mean(frame[:quarter] ** 2)
        rest_energy = np.mean(frame[quarter:] ** 2)
        if first_quarter_energy > 0 and rest_energy / (first_quarter_energy + 1e-10) < 0.3:
            # Energy drops sharply after initial burst = likely notification ping
            return False
    
    return True


# ============================================================================
# Agent Wrapper
# ============================================================================
class LocalFridayAgent:
    def __init__(self):
        self.config = get_config()
        self.logger = setup_logging(self.config)

        self.stt = create_stt(self.config)
        self.tts = create_tts(self.config)

        self.vad = VoiceActivityDetector(
            sample_rate=MIC_SAMPLE_RATE,
            base_threshold=0.02,
            min_duration_seconds=0.15,
        )

        self.agent_graph = None
        self.logger.info("FRIDAY Local Agent created")

    async def initialize(self):
        self.agent_graph = FridayAgentGraph(self.config)
        await self.agent_graph.initialize()

    async def process_message(self, text: str) -> str:
        return await asyncio.wait_for(
            self.agent_graph.run(text),
            timeout=LLM_TIMEOUT,
        )

    async def close(self):
        await self.stt.close()
        await self.tts.close()
        if self.agent_graph:
            await self.agent_graph.close()


# ============================================================================
# Audio Helpers
# ============================================================================
class InterruptiblePlayer:
    """
    Non-blocking audio player with barge-in support.
    
    Plays audio in a background thread while monitoring for stop signal.
    """
    
    def __init__(self):
        self._stop_flag = threading.Event()
        self._play_thread: threading.Thread | None = None
        self._is_playing = False
    
    def play(self, audio: np.ndarray, sample_rate: int) -> None:
        """Start non-blocking playback."""
        import sounddevice as sd
        
        self._stop_flag.clear()
        self._is_playing = True
        
        def _play_worker():
            try:
                # Play in chunks so we can check stop flag
                chunk_samples = int(sample_rate * 0.1)  # 100ms chunks
                idx = 0
                
                with sd.OutputStream(samplerate=sample_rate, channels=1, dtype=np.float32) as stream:
                    while idx < len(audio) and not self._stop_flag.is_set():
                        end = min(idx + chunk_samples, len(audio))
                        chunk = audio[idx:end]
                        stream.write(chunk.reshape(-1, 1))
                        idx = end
            except Exception as e:
                logging.getLogger(__name__).error(f"Playback error: {e}")
            finally:
                self._is_playing = False
        
        self._play_thread = threading.Thread(target=_play_worker, daemon=True)
        self._play_thread.start()
    
    def stop(self) -> None:
        """Stop playback immediately."""
        self._stop_flag.set()
        if self._play_thread and self._play_thread.is_alive():
            self._play_thread.join(timeout=0.5)
        self._is_playing = False
    
    def wait(self) -> None:
        """Wait for playback to finish."""
        if self._play_thread:
            self._play_thread.join()
    
    @property
    def is_playing(self) -> bool:
        return self._is_playing


def capture_speech_with_controller(
    vad: VoiceActivityDetector,
    controller: TurnController,
    sample_rate: int = MIC_SAMPLE_RATE,
) -> np.ndarray | None:
    """
    Capture speech with TurnController state management.
    
    Returns audio array or None if no speech detected.
    """
    import sounddevice as sd

    max_samples = int(MAX_UTTERANCE_SECONDS * sample_rate)
    silence_limit = int(SILENCE_END_SECONDS * sample_rate)

    audio = []
    recording = False
    silence_samples = 0

    controller.transition(TurnState.LISTENING, "capture_start")
    print("\n🎤 Listening...")

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype=np.float32,
        blocksize=MIC_CHUNK,
    ) as stream:
        while len(audio) * MIC_CHUNK < max_samples:
            frame, _ = stream.read(MIC_CHUNK)
            frame = frame.flatten()

            if vad.is_speech(frame):
                if not recording:
                    print("   🔴 Recording")
                    controller.on_speech_start()
                    recording = True
                audio.append(frame)
                silence_samples = 0
            elif recording:
                audio.append(frame)  # Include trailing silence for natural cutoff
                silence_samples += len(frame)
                if silence_samples >= silence_limit:
                    controller.on_speech_end()
                    break

            # Check for timeout
            if controller.is_timed_out():
                print("   ⏰ Listening timeout")
                break

    if not audio:
        controller.transition(TurnState.IDLE, "no_speech")
        return None

    return np.concatenate(audio)


def play_with_barge_in(
    audio: np.ndarray,
    vad: VoiceActivityDetector,
    controller: TurnController,
    player: InterruptiblePlayer,
    sample_rate: int = TTS_SAMPLE_RATE,
) -> bool:
    """
    Play audio with barge-in detection.
    
    Returns True if playback completed, False if interrupted.
    """
    import sounddevice as sd

    controller.transition(TurnState.SPEAKING, "playback_start")
    print("🔊 Speaking...")

    player.play(audio, sample_rate)

    # If barge-in is disabled, don't open the mic during playback.
    if not controller.config.barge_in_enabled:
        player.wait()
        controller.on_playback_done()
        print()
        return True
    
    # Monitor mic for barge-in while playing
    speech_frames = 0
    frames_needed = int((BARGE_IN_SPEECH_MS / 1000) * MIC_SAMPLE_RATE / MIC_CHUNK)
    
    interrupted = False
    
    try:
        with sd.InputStream(
            samplerate=MIC_SAMPLE_RATE,
            channels=1,
            dtype=np.float32,
            blocksize=MIC_CHUNK,
        ) as mic_stream:
            while player.is_playing:
                frame, _ = mic_stream.read(MIC_CHUNK)
                frame = frame.flatten()
                
                # Check energy level to filter out background noise
                rms_energy = np.sqrt(np.mean(frame ** 2))
                is_loud_enough = rms_energy > BARGE_IN_ENERGY_THRESHOLD
                
                # Check if it's likely speech (not a notification/tone/noise)
                is_speech_like = _is_likely_speech(frame) if is_loud_enough else False
                
                if controller.can_interrupt() and vad.is_speech(frame) and is_loud_enough and is_speech_like:
                    speech_frames += 1
                    if speech_frames >= frames_needed:
                        print("\n   ⚡ Barge-in!")
                        player.stop()
                        controller.on_barge_in()
                        interrupted = True
                        break
                else:
                    speech_frames = 0
                
                # Small sleep to not busy-loop
                time.sleep(0.01)
    except Exception as e:
        logging.getLogger(__name__).error(f"Barge-in monitor error: {e}")
    
    if not interrupted:
        player.wait()
        controller.on_playback_done()
        print()
    
    return not interrupted


def _compact_for_tts(text: str, max_chars: int = TTS_MAX_CHARS) -> str:
    """Keep spoken output short to reduce perceived latency."""
    cleaned = " ".join((text or "").strip().split())
    if len(cleaned) <= max_chars:
        return cleaned

    # Try to cut at a sentence boundary first
    for sep in [". ", "? ", "! "]:
        idx = cleaned.rfind(sep, 0, max_chars)
        if idx != -1 and idx > 40:
            return cleaned[: idx + 1].strip()

    return cleaned[:max_chars].rstrip() + "..."


async def main():
    config = get_config()

    print("\n" + "=" * 60)
    print("FRIDAY Local Agent (with Barge-in)")
    print("=" * 60)
    print(f"🎤 STT: {config.stt.platform}")
    print(f"🤖 LLM: {config.llm.platform} ({config.llm.model})")
    print(f"🔊 TTS: {config.tts.platform}")
    print(f"⚡ Barge-in: {'enabled' if BARGE_IN_ENABLED else 'disabled'}")
    print("=" * 60 + "\n")

    agent = LocalFridayAgent()
    await agent.initialize()

    # Initialize TurnController with custom config
    turn_config = TurnConfig(
        listening_timeout=MAX_UTTERANCE_SECONDS,
        processing_timeout=LLM_TIMEOUT,
        barge_in_enabled=BARGE_IN_ENABLED,
        barge_in_delay_ms=200.0,
    )
    controller = TurnController(turn_config)
    player = InterruptiblePlayer()

    print("✅ Agent ready\n")
    print("📋 Tools:")
    for name in TOOL_DESCRIPTIONS:
        print(f" • {name}")
    print("\n💡 Tip: Speak while FRIDAY is talking to interrupt (barge-in)")

    turn = 0

    try:
        while True:
            turn += 1
            print(f"\n{'=' * 40}\nTurn {turn}\n{'=' * 40}")

            # =========== CAPTURE ===========
            t_capture_start = time.perf_counter()
            audio = capture_speech_with_controller(agent.vad, controller)
            t_capture_end = time.perf_counter()
            capture_ms = (t_capture_end - t_capture_start) * 1000

            if audio is None:
                print("(no speech)")
                continue

            # =========== STT ===========
            controller.transition(TurnState.PROCESSING, "stt_start")
            t_stt_start = time.perf_counter()
            try:
                user_text = await asyncio.wait_for(
                    agent.stt.transcribe(audio),
                    timeout=STT_TIMEOUT,
                )
            except Exception as e:
                print(f"❌ STT failed: {e}")
                controller.transition(TurnState.IDLE, "stt_error")
                continue
            t_stt_end = time.perf_counter()
            stt_ms = (t_stt_end - t_stt_start) * 1000

            if not user_text.strip():
                controller.transition(TurnState.IDLE, "empty_transcript")
                continue

            print(f"📝 You: {user_text}")

            if user_text.lower() in {"quit", "exit", "bye"}:
                print("👋 FRIDAY: Goodbye!")
                break

            # =========== AGENT ===========
            t_agent_start = time.perf_counter()
            try:
                response = await agent.process_message(user_text)
            except Exception as e:
                print(f"❌ LLM error: {e}")
                response = "Sorry, I had a processing issue."
            t_agent_end = time.perf_counter()
            agent_ms = (t_agent_end - t_agent_start) * 1000

            print(f"💬 FRIDAY: {response}")

            # =========== TTS ===========
            spoken_text = _compact_for_tts(response)

            t_tts_start = time.perf_counter()
            try:
                t_synth_start = time.perf_counter()
                tts_audio = await asyncio.wait_for(
                    agent.tts.synthesize(spoken_text),
                    timeout=TTS_TIMEOUT,
                )
                t_synth_end = time.perf_counter()
                synth_ms = (t_synth_end - t_synth_start) * 1000

                t_play_start = time.perf_counter()
                completed = play_with_barge_in(tts_audio, agent.vad, controller, player)
                t_play_end = time.perf_counter()
                play_ms = (t_play_end - t_play_start) * 1000

            except Exception as e:
                print(f"❌ TTS error: {e}")
                synth_ms = play_ms = None
                controller.transition(TurnState.IDLE, "tts_error")

            t_tts_end = time.perf_counter()
            tts_ms = (t_tts_end - t_tts_start) * 1000

            # =========== METRICS ===========
            total_ms = capture_ms + stt_ms + agent_ms + tts_ms
            
            status = controller.get_status()
            state_info = f"[{status['state']}]"
            
            if synth_ms is not None and play_ms is not None:
                print(
                    f"⏱️  {state_info} Capture={capture_ms:.0f}ms | STT={stt_ms:.0f}ms | "
                    f"Agent={agent_ms:.0f}ms | Synth={synth_ms:.0f}ms | Play={play_ms:.0f}ms | "
                    f"Total={total_ms:.0f}ms"
                )
            else:
                print(
                    f"⏱️  {state_info} Capture={capture_ms:.0f}ms | STT={stt_ms:.0f}ms | "
                    f"Agent={agent_ms:.0f}ms | TTS={tts_ms:.0f}ms | Total={total_ms:.0f}ms"
                )

    except KeyboardInterrupt:
        print("\n👋 Interrupted")

    finally:
        player.stop()
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
