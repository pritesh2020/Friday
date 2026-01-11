"""
FRIDAY - Local-First Real-Time Voice AI Agent

Main entrypoint using LiveKit Agents for real-time audio transport.
Pipeline: Audio → STT (Whisper) → LLM (Ollama) → TTS (Piper) → Audio

This agent:
1. Joins a LiveKit room
2. Listens for incoming audio from participants
3. Transcribes speech to text using local Whisper
4. Calls Ollama LLM for reasoning (local, no internet)
5. Generates response using local Piper TTS
6. Publishes synthesized audio back to the room

Architecture:
- Clean separation: Transport (LiveKit), Audio (STT/TTS), Reasoning (LLM), Memory
- Session-scoped memory (conversation history)
- Long-term memory (persistent across sessions)
- Extensible tools framework (MCP-ready)
"""

import logging
import asyncio
import os
import json
from typing import Optional, Dict, Any
from pathlib import Path

# Set environment defaults BEFORE importing LiveKit
os.environ.setdefault("LIVEKIT_URL", "ws://localhost:7880")
os.environ.setdefault("LIVEKIT_API_KEY", "devkey")
os.environ.setdefault("LIVEKIT_API_SECRET", "secret")

# LiveKit Agents imports
try:
    from livekit import agents
    from livekit.agents import Agent, JobContext, WorkerOptions, AgentSession
    LIVEKIT_AVAILABLE = True
except ImportError:
    LIVEKIT_AVAILABLE = False
    agents = None
    Agent = None
    JobContext = None
    WorkerOptions = None
    AgentSession = None

# FRIDAY modules
from friday.config import get_config, setup_logging
from friday.llm import OllamaLLM, HybridLLM, Message
from friday.audio import SpeechToText, TextToSpeech, VoiceActivityDetector
from friday.memory import SessionMemory, LongTermMemory
from friday.tools import ToolRegistry, NotesTool
from friday.tools.generic_tools import GENERIC_TOOLS, TOOL_DESCRIPTIONS


# Setup logging
CONFIG = get_config()
LOGGER = setup_logging(CONFIG)


class FridayAgent:
    """
    FRIDAY Voice AI Agent - Main orchestrator.
    
    Coordinates all components:
    - Audio processing (STT, TTS, VAD)
    - LLM reasoning (Ollama)
    - Memory (session + long-term)
    - Tools (note-taking, future: web search, etc.)
    - LiveKit transport
    """
    
    def __init__(self, job_context: JobContext):
        """
        Initialize FRIDAY agent for a LiveKit room.
        
        Args:
            job_context: LiveKit JobContext with room/participant info
        """
        self.context = job_context
        self.logger = logging.getLogger(__name__)
        self.config = CONFIG
        
        # Initialize components
        self._init_audio()
        self._init_llm()
        self._init_memory()
        self._init_tools()
        
        self.logger.info("FRIDAY agent initialized")
    
    def _init_audio(self) -> None:
        """Initialize audio processing (STT, TTS, VAD)."""
        self.logger.debug("Initializing audio processing...")
        
        self.stt = SpeechToText(self.config.stt)
        self.tts = TextToSpeech(self.config.tts)
        self.vad = VoiceActivityDetector(
            sample_rate=16000,
            energy_threshold=0.02,
            min_duration_seconds=0.3,
        )
        
        self.logger.info(
            f"Audio initialized: "
            f"STT={self.config.stt.model_size}, "
            f"TTS={self.config.tts.model_name}"
        )
    
    def _init_llm(self) -> None:
        """Initialize LLM backend (Ollama with optional fallback)."""
        self.logger.debug("Initializing LLM...")
        
        # Primary: Local Ollama
        ollama_llm = OllamaLLM(self.config.ollama)
        
        # Hybrid wrapper (primary + optional secondary)
        # TODO: Add cloud fallback (OpenAI, Anthropic) if configured
        self.llm = HybridLLM(primary=ollama_llm, secondary=None)
        
        self.logger.info(
            f"LLM initialized: Ollama ({self.config.ollama.model_name})"
        )
    
    def _init_memory(self) -> None:
        """Initialize session and long-term memory."""
        self.logger.debug("Initializing memory...")
        
        # Session memory: conversation history within this room
        self.session_memory = SessionMemory(
            max_tokens=self.config.memory.session_max_tokens
        )
        
        # Long-term memory: persistent storage (if enabled)
        if self.config.enable_long_term_memory:
            self.long_term_memory = LongTermMemory(
                db_path=self.config.memory.long_term_db_path
            )
        else:
            self.long_term_memory = None
        
        self.logger.info(
            f"Memory initialized: "
            f"session_max_tokens={self.config.memory.session_max_tokens}, "
            f"long_term={'enabled' if self.long_term_memory else 'disabled'}"
        )
    
    def _init_tools(self) -> None:
        """Initialize tool registry and built-in tools."""
        self.logger.debug("Initializing tools...")
        
        # Simple dict for tools (same as run_local.py)
        self.tools = {}
        self.tool_descriptions = {}
        
        if self.config.enable_tools:
            # Register NotesTool
            self.notes_tool = NotesTool()
            self.tools["notes"] = self.notes_tool
            self.tool_descriptions["notes"] = "Save, load, and manage text notes"
            
            # Register generic tools
            self.tools.update(GENERIC_TOOLS)
            self.tool_descriptions.update(TOOL_DESCRIPTIONS)
        
        self.logger.info(f"Tools initialized: {len(self.tools)} tools registered")
    
    async def on_message(self, message: str, role: str = "user") -> str:
        """
        Process incoming message (from user or internal).
        
        Pipeline:
        1. Store in session memory
        2. Retrieve relevant long-term memories
        3. Call Ollama LLM
        4. Handle tool calls if requested
        5. Generate response
        6. Store response in session memory
        
        Args:
            message: User message text
            role: "user" or "system"
            
        Returns:
            str: Agent response
        """
        self.logger.info(f"Processing {role} message: {message[:100]}...")
        
        # Add to session memory
        self.session_memory.add_message(role, message)
        
        # Build context for LLM
        system_prompt = self._build_system_prompt()
        conversation_history = self.session_memory.get_history()
        
        # TODO: Retrieve relevant long-term memories
        # relevant_memories = await self.long_term_memory.retrieve(message)
        # (add to context if available)
        
        # Call Ollama LLM
        try:
            self.logger.debug("Calling Ollama LLM...")
            initial = await self.llm.generate(
                messages=conversation_history,
                system_prompt=system_prompt,
                max_tokens=self.config.max_response_length,
                temperature=self.config.ollama.temperature,
            )
            draft_text = initial.text.strip()
            self.logger.debug(f"LLM draft: {draft_text[:120]}...")
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            draft_text = "I apologize, but I encountered an error processing your request."

        # Attempt structured tool call
        tool_call = self._parse_tool_call(draft_text)
        if tool_call and self.config.enable_tools:
            final_text = await self._run_tool_and_respond(tool_call)
        else:
            # No tool call, use draft as final
            final_text = draft_text
            self.session_memory.add_message("assistant", final_text)
        
        return final_text

    def _parse_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse a tool call directive from LLM text.

        Expected format (JSON only):
        {"tool": "tool_name", "args": {"key": "value"}}
        """
        try:
            data = json.loads(text)
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if "tool" not in data or "args" not in data:
            return None
        if not isinstance(data["tool"], str) or not isinstance(data["args"], dict):
            return None
        return data

    async def _run_tool_and_respond(self, tool_call: Dict[str, Any]) -> str:
        """Execute a requested tool and get final LLM reply."""
        tool_name = tool_call["tool"]
        args = tool_call.get("args", {})

        if tool_name not in self.tools:
            error_msg = f"Tool '{tool_name}' is not available."
            self.session_memory.add_message("assistant", error_msg)
            return error_msg

        tool_fn = self.tools[tool_name]
        try:
            result = await tool_fn(**args)
        except Exception as e:
            self.logger.error(f"Tool '{tool_name}' failed: {e}")
            result = {"status": "error", "error": str(e)}

        # Record tool call and result in memory
        self.session_memory.add_message("assistant", f"[tool_call:{tool_name} args:{args}]")
        self.session_memory.add_message("tool", json.dumps(result))

        # Ask LLM to formulate final answer with tool result
        system_prompt = self._build_system_prompt()
        conversation_history = self.session_memory.get_history()

        try:
            followup = await self.llm.generate(
                messages=conversation_history,
                system_prompt=system_prompt,
                max_tokens=self.config.max_response_length,
                temperature=self.config.ollama.temperature,
            )
            final_text = followup.text.strip()
        except Exception as e:
            self.logger.error(f"LLM follow-up failed: {e}")
            final_text = "I ran the tool but failed to draft a response."

        self.session_memory.add_message("assistant", final_text)
        return final_text
    
    def _build_system_prompt(self) -> str:
        """
        Build system prompt for Ollama.
        
        Includes:
        - Agent identity and capabilities
        - Available tools
        - Session context
        
        Returns:
            str: System prompt
        """
        prompt = (
            "You are FRIDAY, a helpful local-first voice AI assistant.\n"
            "You run entirely on the user's device with no cloud dependencies.\n"
            "Your capabilities:\n"
            "- Answer questions\n"
            "- Have conversations\n"
            "- Remember information (use create_note tool)\n"
            "- Call tools when needed to answer accurately\n"
            "\nTOOL CALLING RULES:\n"
            "- If a tool is needed, respond ONLY with JSON: {\"tool\": \"name\", \"args\": {...}}\n"
            "- Do not add extra text outside the JSON when requesting a tool\n"
            "- If no tool is needed, reply normally\n"
        )
        
        # Add tool descriptions if enabled
        if self.config.enable_tools:
            prompt += "\nAvailable tools:\n"
            for tool_name, tool_desc in self.tool_descriptions.items():
                prompt += f"- {tool_name}: {tool_desc}\n"
        
        # Add session context
        stats = self.session_memory.get_stats()
        prompt += (
            f"\nCurrent conversation:\n"
            f"- Messages: {stats['num_messages']}\n"
            f"- Duration: {stats['duration_seconds']:.0f}s\n"
        )
        
        return prompt
    
    async def process_audio(self, audio_data: bytes) -> Optional[str]:
        """
        Process incoming audio from LiveKit.
        
        Pipeline: Audio → VAD → STT → LLM → TTS → Audio
        
        Args:
            audio_data: Raw audio bytes (16-bit PCM, 16kHz)
            
        Returns:
            str: Generated response (or None if no speech detected)
        """
        try:
            # Convert bytes to numpy array
            import numpy as np
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # VAD: Check for speech
            if not self.vad.is_speech(audio_array):
                self.logger.debug("No speech detected, skipping transcription")
                return None
            
            # STT: Transcribe audio
            text = await self.stt.transcribe(audio_array, sample_rate=16000)
            
            if not text:
                self.logger.debug("No text transcribed")
                return None
            
            self.logger.info(f"Transcribed: {text}")
            
            # LLM: Generate response
            response = await self.on_message(text, role="user")
            
            return response
        
        except Exception as e:
            self.logger.error(f"Error processing audio: {e}")
            return None
    
    async def synthesize_response(self, text: str) -> Optional[bytes]:
        """
        Synthesize response text to audio.
        
        Args:
            text: Response text
            
        Returns:
            bytes: Audio data (16-bit PCM, 22050Hz) or None if failed
        """
        try:
            # TTS: Generate speech
            audio_array = await self.tts.synthesize(text)
            
            # Convert to bytes
            import numpy as np
            audio_bytes = (audio_array * 32767).astype(np.int16).tobytes()
            
            self.logger.debug(f"Synthesized {len(text)} chars to {len(audio_bytes)} bytes")
            
            return audio_bytes
        
        except Exception as e:
            self.logger.error(f"Error synthesizing audio: {e}")
            return None
    
    async def close(self) -> None:
        """Cleanup resources."""
        self.logger.info("Closing FRIDAY agent...")
        
        try:
            await self.stt.close()
            await self.tts.close()
            
            # Log final session stats
            stats = self.session_memory.get_stats()
            self.logger.info(f"Session stats: {stats}")
        
        except Exception as e:
            self.logger.warning(f"Error during cleanup: {e}")


# LiveKit Agent entrypoint - optional, only if LiveKit is available
if LIVEKIT_AVAILABLE:
    # Create agent server
    agent = agents.AgentServer()
    
    @agent.rtc_session()
    async def procs(ctx: JobContext) -> None:
        """
        Process audio from a LiveKit room.
        
        Args:
            ctx: JobContext with room and participant info
        """
        import asyncio

        # Initialize FRIDAY agent
        friday = FridayAgent(ctx)

        LOGGER.info(f"Agent joined room: {ctx.room.name}")

        async def handle_audio_track(track) -> None:
            """Consume audio frames from a remote track and respond."""
            LOGGER.info("Subscribed to remote audio track; starting stream loop")

            async def _iter_pcm():
                if hasattr(track, "frames"):
                    async for frame in track.frames():
                        data = getattr(frame, "data", None)
                        if data:
                            yield data
                elif hasattr(track, "read"):
                    while True:
                        chunk = await track.read()
                        if not chunk:
                            break
                        yield chunk
                else:
                    LOGGER.warning("Track does not expose frames/read; cannot process audio")
                    return

            async for pcm_bytes in _iter_pcm():
                response_text = await friday.process_audio(pcm_bytes)
                if not response_text:
                    continue
                audio_bytes = await friday.synthesize_response(response_text)
                if not audio_bytes:
                    continue

                # Publish audio back if possible
                if hasattr(ctx, "play_audio"):
                    try:
                        await ctx.play_audio(audio_bytes)
                    except Exception as e:
                        LOGGER.warning(f"Failed to play audio via ctx.play_audio: {e}")
                elif hasattr(ctx, "room") and hasattr(ctx.room, "local_participant") and hasattr(ctx.room.local_participant, "publish_data"):
                    try:
                        await ctx.room.local_participant.publish_data(audio_bytes, reliable=True)
                    except Exception as e:
                        LOGGER.warning(f"Failed to publish audio via data channel: {e}")
                else:
                    LOGGER.warning("No audio publish method available; response audio dropped")

        # Subscribe to incoming audio tracks if the SDK exposes a hook
        if hasattr(ctx, "room") and hasattr(ctx.room, "on_track_subscribed"):
            @ctx.room.on_track_subscribed
            async def _on_track_subscribed(track, publication, participant):
                if getattr(track, "kind", None) == "audio":
                    await handle_audio_track(track)
        else:
            LOGGER.warning("LiveKit room does not expose on_track_subscribed; audio handling may not work")

        # Keep running until LiveKit shuts us down
        shutdown_event = asyncio.Event()
        try:
            await shutdown_event.wait()
        finally:
            LOGGER.info("Agent shutting down")
            await friday.close()
    
    
    if __name__ == "__main__":
        # Run agent with LiveKit configuration
        import os
        print("\n" + "="*70)
        print("🤖 FRIDAY Agent - LiveKit Version")
        print("="*70)
        print(f"\n📡 LiveKit Server: {os.getenv('LIVEKIT_URL')}")
        print(f"🔑 API Key: {os.getenv('LIVEKIT_API_KEY')}")
        print(f"🔒 API Secret: {os.getenv('LIVEKIT_API_SECRET')}")
        print("\n⏳ Starting agent...\n")
        print("="*70 + "\n")
        agents.cli.run_app(agent)
