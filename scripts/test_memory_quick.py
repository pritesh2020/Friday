"""Quick memory test."""
import asyncio
from friday.memory.vector_store import VectorStore

async def test():
    vs = VectorStore()
    await vs.initialize()
    
    # Get stats
    stats = await vs.get_stats()
    print(f"✓ Documents in memory: {stats['document_count']}")
    
    # Test search
    print("\nSearch 'what time is it':")
    results = await vs.search("what time is it", k=3)
    for r in results:
        print(f"  - {r['text'][:70]}... (dist={r['distance']:.3f})")
    
    # Test storing new memory
    print("\nStoring new memory...")
    doc_id = await vs.upsert("User's favorite programming language is Python", {"type": "preference"})
    print(f"  ✓ Stored: {doc_id}")
    
    # Search for it
    print("\nSearch 'favorite programming language':")
    results = await vs.search("favorite programming language", k=2)
    for r in results:
        print(f"  - {r['text'][:70]}... (dist={r['distance']:.3f})")
    
    print("\n✓ Memory system working!")

if __name__ == "__main__":
    asyncio.run(test())
