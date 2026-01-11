"""
Session Memory Module

Short-term conversation memory within a single LiveKit session.
Clears when the room closes.
Used for immediate context and conversation history.
"""

import logging
from typing import List, Optional
from datetime import datetime

from friday.llm.base import Message


logger = logging.getLogger(__name__)


class SessionMemory:
    """
    Session-scoped conversation memory.
    
    Stores conversation history within a single LiveKit room.
    Automatically cleared when the session ends.
    
    Characteristics:
    - Fast access (in-memory)
    - Limited by max_tokens to prevent context explosion
    - Used for immediate conversational context
    - NOT persisted to disk
    """
    
    def __init__(self, max_tokens: int = 4096):
        """
        Initialize session memory.
        
        Args:
            max_tokens: Maximum tokens before summarization/cleanup
        """
        self.max_tokens = max_tokens
        self.messages: List[Message] = []
        self.metadata: dict = {}
        self.logger = logging.getLogger(__name__)
        self.created_at = datetime.now()
        self._char_count = 0
    
    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to session memory.
        
        Args:
            role: "user", "assistant", or "system"
            content: Message text
        """
        msg = Message(role=role, content=content)
        self.messages.append(msg)
        self._char_count += len(content)
        
        self.logger.debug(
            f"Session memory: Added {role} message ({len(content)} chars). "
            f"Total messages: {len(self.messages)}"
        )
        
        # TODO: Check token count and trigger summarization if needed
        self._check_and_cleanup()
    
    def get_history(self) -> List[Message]:
        """
        Get complete conversation history.
        
        Returns:
            List of Message objects
        """
        return self.messages.copy()
    
    def get_recent(self, num_messages: int = 10) -> List[Message]:
        """
        Get recent N messages from conversation.
        
        Args:
            num_messages: Number of recent messages to retrieve
            
        Returns:
            List of Message objects (most recent last)
        """
        return self.messages[-num_messages:] if self.messages else []
    
    def set_context(self, key: str, value: str) -> None:
        """
        Store context metadata (e.g., user name, location).
        
        Args:
            key: Context key
            value: Context value
        """
        self.metadata[key] = value
        self.logger.debug(f"Session context: {key} = {value}")
    
    def get_context(self, key: str, default: str = None) -> Optional[str]:
        """
        Retrieve stored context.
        
        Args:
            key: Context key
            default: Default value if key not found
            
        Returns:
            Context value or default
        """
        return self.metadata.get(key, default)
    
    def clear(self) -> None:
        """Clear all session memory."""
        self.messages.clear()
        self.metadata.clear()
        self._char_count = 0
        self.logger.info("Session memory cleared")
    
    def _check_and_cleanup(self) -> None:
        """
        Check token count and cleanup if needed.
        
        TODO: Implement token counting and summarization.
        Current implementation is a placeholder.
        
        Strategy:
        1. Estimate tokens (4 chars ~ 1 token)
        2. If > max_tokens, summarize oldest messages
        3. Keep recent messages intact
        """
        # Rough estimate: 4 characters per token
        estimated_tokens = self._char_count // 4
        
        if estimated_tokens > self.max_tokens:
            self.logger.warning(
                f"Session memory approaching limit: "
                f"{estimated_tokens}/{self.max_tokens} tokens"
            )
            
            # TODO: Call LLM to summarize oldest messages.
            # For now: keep the earliest system message (if any) and the most recent messages.
            keep_last = 20
            if len(self.messages) > keep_last:
                system_messages = [m for m in self.messages if m.role == "system"]
                pinned_system = system_messages[0] if system_messages else None

                recent = self.messages[-keep_last:]
                if pinned_system:
                    recent_wo_system = [m for m in recent if m is not pinned_system and m.role != "system"]
                    new_messages = [pinned_system] + recent_wo_system
                else:
                    new_messages = recent

                removed = len(self.messages) - len(new_messages)
                self.messages = new_messages
                self._char_count = sum(len(m.content) for m in self.messages)
                self.logger.info(f"Trimmed {removed} oldest messages")
    
    def get_token_estimate(self) -> int:
        """
        Estimate total tokens in session memory.
        
        Returns:
            int: Approximate token count
        """
        return self._char_count // 4
    
    def get_stats(self) -> dict:
        """
        Get session statistics.
        
        Returns:
            dict with message count, token estimate, etc.
        """
        return {
            "num_messages": len(self.messages),
            "estimated_tokens": self.get_token_estimate(),
            "user_messages": sum(1 for m in self.messages if m.role == "user"),
            "assistant_messages": sum(1 for m in self.messages if m.role == "assistant"),
            "duration_seconds": (datetime.now() - self.created_at).total_seconds(),
        }
