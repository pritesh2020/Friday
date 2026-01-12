"""
Turn Controller - Phase 3: Interaction Control

Owns:
- Speaking vs listening state
- Barge-in policy (interrupt TTS on user speech)
- Timing and silence handling
- "Who owns the mic right now?"

This is a POLICY object, not an orchestrator.
run_local.py still handles audio; TurnController just decides what to do.

Usage:
    controller = TurnController()
    
    # In main loop:
    if controller.state == TurnState.IDLE:
        controller.transition(TurnState.LISTENING)
    
    # During playback:
    if controller.can_interrupt() and vad.is_speech(frame):
        controller.on_barge_in()
"""

import logging
import time
from enum import Enum
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class TurnState(str, Enum):
    """Explicit turn states for voice interaction."""
    IDLE = "idle"              # Waiting, not actively listening
    LISTENING = "listening"    # Actively capturing user speech
    PROCESSING = "processing"  # STT + Agent + waiting for response
    SPEAKING = "speaking"      # Playing TTS audio


class TurnEvent(str, Enum):
    """Events emitted by the controller."""
    SPEECH_START = "speech_start"     # User started speaking
    SPEECH_END = "speech_end"         # User stopped speaking (silence detected)
    BARGE_IN = "barge_in"             # User interrupted TTS
    TIMEOUT = "timeout"               # State timed out
    RESPONSE_READY = "response_ready" # Agent response available
    PLAYBACK_DONE = "playback_done"   # TTS finished playing


@dataclass
class TurnConfig:
    """Configuration for turn controller behavior."""
    # Timeouts per state (seconds)
    idle_timeout: float = 30.0        # How long to stay idle before sleeping
    listening_timeout: float = 10.0   # Max time to wait for speech
    processing_timeout: float = 30.0  # Max time for STT + Agent
    speaking_timeout: float = 60.0    # Max TTS playback time
    
    # Barge-in settings
    barge_in_enabled: bool = True     # Allow interrupting TTS
    barge_in_delay_ms: float = 200.0  # Ignore speech for first N ms of playback
    barge_in_threshold: float = 0.03  # VAD energy threshold for barge-in
    
    # Silence detection
    silence_duration_ms: float = 800.0  # Silence duration to end turn


class TurnController:
    """
    State machine for voice turn-taking.
    
    This is a POLICY object:
    - It tracks state and decides transitions
    - It does NOT handle audio directly
    - run_local.py feeds it events and asks it what to do
    """
    
    def __init__(self, config: Optional[TurnConfig] = None):
        """
        Initialize turn controller.
        
        Args:
            config: Optional TurnConfig (uses defaults if not provided)
        """
        self.config = config or TurnConfig()
        self._state = TurnState.IDLE
        self._state_entered_at: float = time.time()
        self._playback_started_at: Optional[float] = None
        
        # Event callbacks (optional)
        self._callbacks: Dict[TurnEvent, Callable] = {}
        
        logger.info(f"TurnController initialized (barge_in={self.config.barge_in_enabled})")
    
    @property
    def state(self) -> TurnState:
        """Current turn state."""
        return self._state
    
    @property
    def time_in_state(self) -> float:
        """Seconds spent in current state."""
        return time.time() - self._state_entered_at
    
    def transition(self, new_state: TurnState, reason: str = "") -> bool:
        """
        Transition to a new state.
        
        Args:
            new_state: Target state
            reason: Optional reason for logging
            
        Returns:
            True if transition was valid, False if rejected
        """
        old_state = self._state
        
        # Validate transition (optional: add rules here)
        # For now, allow all transitions but log them
        
        self._state = new_state
        self._state_entered_at = time.time()
        
        if new_state == TurnState.SPEAKING:
            self._playback_started_at = time.time()
        else:
            self._playback_started_at = None
        
        logger.info(f"Turn: {old_state.value} → {new_state.value} ({reason or 'no reason'})")
        
        return True
    
    def can_interrupt(self) -> bool:
        """
        Check if barge-in (interruption) is allowed right now.
        
        Returns:
            True if user speech should interrupt current activity
        """
        if not self.config.barge_in_enabled:
            return False
        
        if self._state != TurnState.SPEAKING:
            return False
        
        # Don't allow barge-in in first N ms of playback
        if self._playback_started_at:
            elapsed_ms = (time.time() - self._playback_started_at) * 1000
            if elapsed_ms < self.config.barge_in_delay_ms:
                return False
        
        return True
    
    def get_timeout(self) -> float:
        """
        Get timeout for current state.
        
        Returns:
            Timeout in seconds
        """
        timeouts = {
            TurnState.IDLE: self.config.idle_timeout,
            TurnState.LISTENING: self.config.listening_timeout,
            TurnState.PROCESSING: self.config.processing_timeout,
            TurnState.SPEAKING: self.config.speaking_timeout,
        }
        return timeouts.get(self._state, 30.0)
    
    def is_timed_out(self) -> bool:
        """Check if current state has timed out."""
        return self.time_in_state > self.get_timeout()
    
    def on_barge_in(self) -> None:
        """
        Handle barge-in event (user interrupted TTS).
        
        Transitions to LISTENING and emits event.
        """
        if self._state == TurnState.SPEAKING:
            logger.info("Barge-in detected!")
            self.transition(TurnState.LISTENING, reason="barge_in")
            self._emit(TurnEvent.BARGE_IN)
    
    def on_speech_start(self) -> None:
        """Handle user speech start detection."""
        if self._state == TurnState.IDLE:
            self.transition(TurnState.LISTENING, reason="speech_detected")
        self._emit(TurnEvent.SPEECH_START)
    
    def on_speech_end(self) -> None:
        """Handle end of user speech (silence detected)."""
        if self._state == TurnState.LISTENING:
            self.transition(TurnState.PROCESSING, reason="silence_detected")
        self._emit(TurnEvent.SPEECH_END)
    
    def on_response_ready(self) -> None:
        """Handle agent response ready."""
        if self._state == TurnState.PROCESSING:
            self.transition(TurnState.SPEAKING, reason="response_ready")
        self._emit(TurnEvent.RESPONSE_READY)
    
    def on_playback_done(self) -> None:
        """Handle TTS playback completed."""
        if self._state == TurnState.SPEAKING:
            self.transition(TurnState.IDLE, reason="playback_done")
        self._emit(TurnEvent.PLAYBACK_DONE)
    
    def register_callback(self, event: TurnEvent, callback: Callable) -> None:
        """
        Register a callback for an event.
        
        Args:
            event: Event type
            callback: Function to call when event occurs
        """
        self._callbacks[event] = callback
    
    def _emit(self, event: TurnEvent) -> None:
        """Emit an event to registered callback."""
        if event in self._callbacks:
            try:
                self._callbacks[event]()
            except Exception as e:
                logger.error(f"Callback error for {event}: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get current controller status (for debugging/UI).
        
        Returns:
            Status dict
        """
        return {
            "state": self._state.value,
            "time_in_state": round(self.time_in_state, 2),
            "timeout": self.get_timeout(),
            "is_timed_out": self.is_timed_out(),
            "can_interrupt": self.can_interrupt(),
            "barge_in_enabled": self.config.barge_in_enabled,
        }
