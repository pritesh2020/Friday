"""
Long-Term Memory Module

Persistent memory using local vector database (FAISS or Chroma).
Stores user facts, preferences, previous conversations.
Only written explicitly (e.g., "remember this").
Retrieved via semantic similarity before LLM calls.
"""

import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    Persistent semantic memory using vector embeddings.
    
    Characteristics:
    - Local-only storage (FAISS or Chroma)
    - Written explicitly (not automatically)
    - Retrieved via semantic search
    - Persistent across sessions
    - Organized by category (facts, preferences, events, etc.)
    
    TODO: Implement actual vector DB integration (FAISS or Chroma).
    Current implementation uses JSON for simplicity.
    """
    
    def __init__(
        self,
        db_path: str = "data/memories.db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Initialize long-term memory.
        
        Args:
            db_path: Path to vector database or JSON file
            embedding_model: Model to use for embeddings
        """
        self.db_path = Path(db_path)
        self.embedding_model = embedding_model
        self.logger = logging.getLogger(__name__)
        
        # For now, use JSON-based storage
        # TODO: Replace with actual vector DB (FAISS, Chroma)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memories: List[Dict[str, Any]] = []
        
        # Load existing memories
        self._load_from_disk()
        
        # Lazy-load embedding model
        self.embeddings = None
    
    async def add_memory(
        self,
        content: str,
        category: str = "general",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
    ) -> str:
        """
        Store a long-term memory.
        
        Args:
            content: Memory text (e.g., "User prefers coffee at 8am")
            category: Type of memory (facts, preferences, events, etc.)
            tags: Optional tags for filtering
            metadata: Additional metadata
            
        Returns:
            str: Memory ID
        """
        memory_id = f"mem_{datetime.now().timestamp()}"
        
        memory = {
            "id": memory_id,
            "content": content,
            "category": category,
            "tags": tags or [],
            "metadata": metadata or {},
            "created_at": datetime.now().isoformat(),
            "accessed_at": datetime.now().isoformat(),
            "access_count": 0,
        }
        
        self.memories.append(memory)
        self._save_to_disk()
        
        self.logger.info(
            f"Stored long-term memory: {category}/{memory_id} "
            f"({len(content)} chars)"
        )
        
        return memory_id
    
    async def retrieve(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories via semantic search.
        
        TODO: Implement actual semantic similarity search using embeddings.
        Current implementation uses simple string matching.
        
        Args:
            query: Search query
            category: Filter by category (optional)
            top_k: Number of results to return
            
        Returns:
            List of relevant memories (best matches first)
        """
        self.logger.debug(
            f"Retrieving memories: query='{query}', "
            f"category={category}, top_k={top_k}"
        )
        
        # TODO: Use semantic embeddings for real similarity search
        # For now, use simple keyword matching
        results = []
        
        for memory in self.memories:
            # Filter by category if specified
            if category and memory["category"] != category:
                continue
            
            # Simple keyword matching (FUTURE: semantic similarity)
            query_lower = query.lower()
            content_lower = memory["content"].lower()
            
            if query_lower in content_lower or any(
                tag.lower() in query_lower for tag in memory["tags"]
            ):
                results.append(memory)
        
        # Sort by relevance (access count, recency)
        results.sort(
            key=lambda m: (m["access_count"], m["created_at"]),
            reverse=True
        )
        
        # Update access metadata
        for memory in results[:top_k]:
            memory["accessed_at"] = datetime.now().isoformat()
            memory["access_count"] += 1
        
        self._save_to_disk()
        
        self.logger.debug(f"Found {len(results[:top_k])} matching memories")
        
        return results[:top_k]
    
    async def retrieve_category(
        self,
        category: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Get all memories in a category.
        
        Args:
            category: Memory category
            limit: Maximum results
            
        Returns:
            List of memories in category
        """
        results = [m for m in self.memories if m["category"] == category]
        results.sort(key=lambda m: m["created_at"], reverse=True)
        return results[:limit]
    
    async def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> bool:
        """
        Update an existing memory.
        
        Args:
            memory_id: ID of memory to update
            content: New content (optional)
            category: New category (optional)
            tags: New tags (optional)
            
        Returns:
            bool: True if updated, False if not found
        """
        for memory in self.memories:
            if memory["id"] == memory_id:
                if content:
                    memory["content"] = content
                if category:
                    memory["category"] = category
                if tags:
                    memory["tags"] = tags
                
                memory["accessed_at"] = datetime.now().isoformat()
                self._save_to_disk()
                
                self.logger.info(f"Updated memory: {memory_id}")
                return True
        
        self.logger.warning(f"Memory not found: {memory_id}")
        return False
    
    async def delete_memory(self, memory_id: str) -> bool:
        """
        Delete a memory.
        
        Args:
            memory_id: ID of memory to delete
            
        Returns:
            bool: True if deleted, False if not found
        """
        for i, memory in enumerate(self.memories):
            if memory["id"] == memory_id:
                self.memories.pop(i)
                self._save_to_disk()
                self.logger.info(f"Deleted memory: {memory_id}")
                return True
        
        return False
    
    async def clear_category(self, category: str) -> int:
        """
        Clear all memories in a category.
        
        Args:
            category: Category to clear
            
        Returns:
            int: Number of memories deleted
        """
        original_count = len(self.memories)
        self.memories = [m for m in self.memories if m["category"] != category]
        deleted = original_count - len(self.memories)
        
        if deleted > 0:
            self._save_to_disk()
            self.logger.info(f"Cleared {deleted} memories in category: {category}")
        
        return deleted
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get memory statistics.
        
        Returns:
            dict with counts, categories, etc.
        """
        categories = {}
        for memory in self.memories:
            cat = memory["category"]
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            "total_memories": len(self.memories),
            "categories": categories,
            "size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }
    
    def _load_from_disk(self) -> None:
        """Load memories from JSON file."""
        try:
            if self.db_path.exists():
                with open(self.db_path, "r") as f:
                    self.memories = json.load(f)
                self.logger.info(
                    f"Loaded {len(self.memories)} memories from {self.db_path}"
                )
        except Exception as e:
            self.logger.warning(f"Failed to load memories: {e}")
            self.memories = []
    
    def _save_to_disk(self) -> None:
        """Save memories to JSON file."""
        try:
            with open(self.db_path, "w") as f:
                json.dump(self.memories, f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save memories: {e}")
