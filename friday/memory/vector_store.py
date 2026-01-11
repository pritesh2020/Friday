"""
Vector Store module using ChromaDB.

Provides persistent vector storage for long-term memory retrieval.
"""

import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)

# Lazy import chromadb to avoid startup cost if not used
_chroma_client = None
_chroma_collection = None


class VectorStore:
    """
    ChromaDB-based vector store for FRIDAY's long-term memory.
    
    Features:
    - Persistent storage on disk
    - Semantic search with nomic-embed-text
    - Metadata filtering
    - Automatic ID generation
    
    Usage:
        store = VectorStore()
        await store.initialize()
        await store.upsert("Remember this fact", {"type": "note"})
        results = await store.search("what did I say?", k=4)
    """
    
    def __init__(
        self,
        persist_path: Optional[str] = None,
        collection_name: str = "friday_memory",
        embedding_model: str = "nomic-embed-text",
    ):
        """
        Initialize vector store.
        
        Args:
            persist_path: Path to persist Chroma data (default: ~/.friday/vector/chroma_db)
            collection_name: Name of the Chroma collection
            embedding_model: Ollama model for embeddings
        """
        if persist_path is None:
            persist_path = str(Path.home() / ".friday" / "vector" / "chroma_db")
        
        self.persist_path = persist_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        
        self._client = None
        self._collection = None
        self._embedder = None
        self._initialized = False
        
        logger.info(f"VectorStore configured: path={persist_path}, collection={collection_name}")
    
    async def initialize(self) -> None:
        """
        Initialize Chroma client and collection.
        
        Must be called before using the store.
        """
        if self._initialized:
            return
        
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("chromadb not installed. Run: pip install chromadb")
        
        # Import embeddings
        from friday.memory.embeddings import OllamaEmbeddings
        
        # Ensure persist directory exists
        Path(self.persist_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize Chroma client (persistent)
        self._client = chromadb.PersistentClient(
            path=self.persist_path,
            settings=Settings(anonymized_telemetry=False),
        )
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        
        # Initialize embedder
        self._embedder = OllamaEmbeddings(model=self.embedding_model)
        
        # Ensure embedding model is available
        await self._embedder.ensure_model()
        
        self._initialized = True
        logger.info(f"VectorStore initialized: {self._collection.count()} documents in collection")
    
    def _ensure_initialized(self) -> None:
        """Raise if not initialized."""
        if not self._initialized:
            raise RuntimeError("VectorStore not initialized. Call await store.initialize() first.")
    
    async def upsert(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """
        Insert or update a document.
        
        Args:
            text: Document text to embed and store
            metadata: Optional metadata dict (e.g., {"type": "note", "source": "user"})
            doc_id: Optional document ID (auto-generated if not provided)
            
        Returns:
            Document ID
        """
        self._ensure_initialized()
        
        if not text or not text.strip():
            raise ValueError("Cannot upsert empty text")
        
        # Generate ID if not provided
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        
        # Add timestamp to metadata
        if metadata is None:
            metadata = {}
        metadata["created_at"] = datetime.now().isoformat()
        metadata["text_preview"] = text[:100]  # Store preview for debugging
        
        # Get embedding
        embedding = await self._embedder.embed(text)
        
        # Upsert to Chroma
        self._collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata],
        )
        
        logger.debug(f"Upserted document: id={doc_id}, text={text[:50]}...")
        return doc_id
    
    async def upsert_batch(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Insert or update multiple documents.
        
        Args:
            texts: List of document texts
            metadatas: Optional list of metadata dicts
            doc_ids: Optional list of document IDs
            
        Returns:
            List of document IDs
        """
        self._ensure_initialized()
        
        if not texts:
            return []
        
        # Generate IDs if not provided
        if doc_ids is None:
            doc_ids = [str(uuid.uuid4()) for _ in texts]
        
        # Prepare metadatas
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        # Add timestamps
        now = datetime.now().isoformat()
        for i, meta in enumerate(metadatas):
            meta["created_at"] = now
            meta["text_preview"] = texts[i][:100] if texts[i] else ""
        
        # Get embeddings
        embeddings = await self._embedder.embed_batch(texts)
        
        # Upsert to Chroma
        self._collection.upsert(
            ids=doc_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        
        logger.debug(f"Upserted {len(texts)} documents")
        return doc_ids
    
    async def search(
        self,
        query: str,
        k: int = 4,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            k: Number of results to return
            where: Optional metadata filter (e.g., {"type": "note"})
            where_document: Optional document content filter
            
        Returns:
            List of results with keys: id, text, metadata, distance
        """
        self._ensure_initialized()
        
        if not query or not query.strip():
            return []
        
        # Get query embedding
        query_embedding = await self._embedder.embed(query)
        
        # Search Chroma
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances"],
        )
        
        # Format results
        formatted = []
        if results and results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                formatted.append({
                    "id": doc_id,
                    "text": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                })
        
        logger.debug(f"Search '{query[:30]}...' returned {len(formatted)} results")
        return formatted
    
    async def delete(self, doc_id: str) -> bool:
        """
        Delete a document by ID.
        
        Args:
            doc_id: Document ID to delete
            
        Returns:
            True if deleted
        """
        self._ensure_initialized()
        
        try:
            self._collection.delete(ids=[doc_id])
            logger.debug(f"Deleted document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False
    
    async def delete_by_metadata(self, where: Dict[str, Any]) -> int:
        """
        Delete documents matching metadata filter.
        
        Args:
            where: Metadata filter (e.g., {"type": "note", "session_id": "abc"})
            
        Returns:
            Number of documents deleted
        """
        self._ensure_initialized()
        
        # Get matching IDs first
        results = self._collection.get(where=where, include=[])
        
        if results and results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.debug(f"Deleted {len(results['ids'])} documents matching {where}")
            return len(results["ids"])
        
        return 0
    
    def count(self) -> int:
        """Return total number of documents in collection."""
        self._ensure_initialized()
        return self._collection.count()
    
    async def clear(self) -> None:
        """Clear all documents from the collection."""
        self._ensure_initialized()
        
        # Delete and recreate collection
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        
        logger.info("VectorStore cleared")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        self._ensure_initialized()
        
        return {
            "collection_name": self.collection_name,
            "document_count": self._collection.count(),
            "persist_path": self.persist_path,
            "embedding_model": self.embedding_model,
        }

    async def close(self) -> None:
        """Release resources (HTTP clients, etc.)."""
        if self._embedder is not None:
            close_fn = getattr(self._embedder, "close", None)
            if callable(close_fn):
                await close_fn()


# Global instance for convenience
_default_store: Optional[VectorStore] = None


async def get_vector_store() -> VectorStore:
    """
    Get the default vector store instance (lazy initialization).
    
    Returns:
        Initialized VectorStore
    """
    global _default_store
    
    if _default_store is None:
        _default_store = VectorStore()
        await _default_store.initialize()
    
    return _default_store
