"""
Interaction module: Turn control and UX state management.

Provides abstractions for:
- Turn-taking (who owns the mic)
- Barge-in policy
- State transitions (idle → listening → processing → speaking)
"""

from friday.interaction.turn_controller import (
    TurnState,
    TurnController,
    TurnEvent,
    TurnConfig,
)

__all__ = [
    "TurnState",
    "TurnController",
    "TurnEvent",
    "TurnConfig",
]
