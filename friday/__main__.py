"""
FRIDAY Agent - Main entrypoint for python -m friday or python -m friday.agent

This module provides the entry point for running the FRIDAY agent with LiveKit.

Usage:
    python -m friday                 # Run the agent
    python -m friday.agent           # Alternative syntax
    python -m livekit.agents dev     # Using livekit CLI
"""

import sys
from friday.agent import agent, LIVEKIT_AVAILABLE

if __name__ == "__main__":
    if not LIVEKIT_AVAILABLE:
        print("❌ LiveKit agents not installed")
        print("   Install with: pip install livekit-agents")
        sys.exit(1)
    
    # Import and run the livekit CLI
    from livekit import agents
    
    # Run the agent with LiveKit CLI
    agents.cli.run_app(agent)
