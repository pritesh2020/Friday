"""
Notes Tool

Simple note-taking tool for the LLM.
Examples: "write a note that...", "remember that...", "take a note of..."
"""

import logging
from datetime import datetime
from typing import List, Optional
from pathlib import Path
import json

from friday.tools.base import BaseTool, ToolDefinition, ToolParameter


logger = logging.getLogger(__name__)


class NotesTool(BaseTool):
    """
    Tool for creating and managing notes.
    
    The LLM can use this to:
    - Create notes
    - Store user information
    - Save important facts
    
    Notes are stored locally in JSON format.
    """
    
    def __init__(self, notes_dir: str = "data/notes"):
        """
        Initialize notes tool.
        
        Args:
            notes_dir: Directory to store notes
        """
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
    
    def get_definition(self) -> ToolDefinition:
        """
        Define the notes tool for the LLM.
        
        Returns:
            ToolDefinition with name, description, parameters
        """
        return ToolDefinition(
            name="create_note",
            description="Create a note or remember information. "
                        "Use this to store facts, preferences, or important information.",
            parameters=[
                ToolParameter(
                    name="content",
                    type="string",
                    description="The note content (what to remember)",
                    required=True,
                ),
                ToolParameter(
                    name="title",
                    type="string",
                    description="Optional title for the note",
                    required=False,
                ),
                ToolParameter(
                    name="category",
                    type="string",
                    description="Note category (e.g., preferences, facts, todo)",
                    required=False,
                    enum=["preferences", "facts", "todo", "meeting", "other"],
                    default="other",
                ),
            ],
            category="memory",
        )
    
    async def execute(
        self,
        content: str,
        title: Optional[str] = None,
        category: str = "other",
        **kwargs
    ) -> str:
        """
        Create a note.
        
        Args:
            content: Note content
            title: Optional title
            category: Note category
            **kwargs: Unused
            
        Returns:
            str: Confirmation message
        """
        if not content or not content.strip():
            return "Error: Note content cannot be empty"
        
        # Create note metadata
        timestamp = datetime.now().isoformat()
        note_id = f"note_{datetime.now().timestamp()}"
        
        note = {
            "id": note_id,
            "title": title or f"Note {timestamp}",
            "content": content.strip(),
            "category": category,
            "created_at": timestamp,
        }
        
        # Save to JSON file
        note_file = self.notes_dir / f"{note_id}.json"
        
        try:
            with open(note_file, "w") as f:
                json.dump(note, f, indent=2)
            
            self.logger.info(
                f"Created note: {note_id} ({category}) - {len(content)} chars"
            )
            
            return (
                f"✓ Note saved: {note['title']}\n"
                f"Category: {category}\n"
                f"Content: {content[:100]}{'...' if len(content) > 100 else ''}"
            )
        
        except Exception as e:
            self.logger.error(f"Failed to save note: {e}")
            return f"Error: Failed to save note - {e}"
    
    async def get_notes(
        self,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> List[dict]:
        """
        Retrieve notes.
        
        Args:
            category: Filter by category
            limit: Maximum notes to retrieve
            
        Returns:
            List of note dictionaries
        """
        notes = []
        
        for note_file in sorted(self.notes_dir.glob("note_*.json"), reverse=True):
            try:
                with open(note_file, "r") as f:
                    note = json.load(f)
                
                if category and note.get("category") != category:
                    continue
                
                notes.append(note)
                
                if len(notes) >= limit:
                    break
            
            except Exception as e:
                self.logger.warning(f"Failed to load note {note_file}: {e}")
        
        return notes
