"""
FRIDAY Local Runner (Improved & Reliable)

STT → Agent Graph → TTS
Designed for robustness and natural turn-based conversation.
"""

import asyncio
import logging
import numpy as np
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))

from friday.config import get_config, setup_logging
from friday.audio import VoiceActivityDetector, create_stt, create_tts
from friday.agent_graph import FridayAgentGraph
from friday.tools.generic_tools import TOOL_DESCRIPTIONS


MAX_UTTERANCE_SECONDS = 10.0
STT_TIMEOUT = 15
LLM_TIMEOUT = 30
TTS_TIMEOUT = 20


class LocalFridayAgent:
    def __init__(self):
        self.config = get_config()
        self.logger = setup_logging(self.config)

        self.stt = create_stt(self.config)
        self.tts = create_tts(self.config)

        self.vad = VoiceActivityDetector(
            sample_rate=16000,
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


def capture_speech(vad, sample_rate=16000):
    """Robust VAD-based speech capture."""
    import sounddevice as sd

    chunk = 512
    max_samples = int(MAX_UTTERANCE_SECONDS * sample_rate)

    audio = []
    recording = False
    silence_samples = 0
    silence_limit = int(0.8 * sample_rate)

    print("\n🎤 Listening...")

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype=np.float32,
        blocksize=chunk,
    ) as stream:

        while len(audio) < max_samples:
            frame, _ = stream.read(chunk)
            frame = frame.flatten()

            if vad.is_speech(frame):
                if not recording:
                    print("   🔴 Recording")
                    recording = True
                audio.append(frame)
                silence_samples = 0
            elif recording:
                silence_samples += len(frame)
                if silence_samples >= silence_limit:
                    break

    if not audio:
        return None

    return np.concatenate(audio)


def play_audio(audio: np.ndarray, sample_rate: int):
    import sounddevice as sd

    print("🔊 Speaking...\n")
    sd.play(audio, samplerate=sample_rate, blocking=True)


async def main():
    config = get_config()

    print("\n" + "=" * 60)
    print("FRIDAY Local Agent (Reliable Mode)")
    print("=" * 60)
    print(f"🎤 STT: {config.stt.platform}")
    print(f"🤖 LLM: {config.llm.platform} ({config.llm.model})")
    print(f"🔊 TTS: {config.tts.platform}")
    print("=" * 60 + "\n")

    agent = LocalFridayAgent()
    await agent.initialize()

    print("✅ Agent ready\n")
    print("📋 Tools:")
    for name in TOOL_DESCRIPTIONS:
        print(f" • {name}")

    turn = 0

    try:
        while True:
            turn += 1
            print(f"\n{'=' * 40}\nTurn {turn}\n{'=' * 40}")

            audio = capture_speech(agent.vad)
            if audio is None:
                print("(no speech)")
                continue

            try:
                user_text = await asyncio.wait_for(
                    agent.stt.transcribe(audio),
                    timeout=STT_TIMEOUT,
                )
            except Exception as e:
                print(f"❌ STT failed: {e}")
                continue

            if not user_text.strip():
                continue

            print(f"📝 You: {user_text}")

            if user_text.lower() in {"quit", "exit", "bye"}:
                print("👋 FRIDAY: Goodbye!")
                break

            try:
                response = await agent.process_message(user_text)
            except Exception as e:
                print(f"❌ LLM error: {e}")
                response = "Sorry, I had a processing issue."

            print(f"💬 FRIDAY: {response}")

            try:
                tts_audio = await asyncio.wait_for(
                    agent.tts.synthesize(response),
                    timeout=TTS_TIMEOUT,
                )
                play_audio(tts_audio, 22050)
            except Exception as e:
                print(f"❌ TTS error: {e}")

    except KeyboardInterrupt:
        print("\n👋 Interrupted")

    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
