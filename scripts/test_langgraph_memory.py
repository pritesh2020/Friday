"""
Smoke test for FridayAgentGraph.

Tests the full LangGraph pipeline:
1. Vector memory (upsert, search)
2. Agent run (ingest → retrieve → plan → tool_exec → respond)
3. Tool integration
"""

import asyncio
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def test_embeddings():
    """Test embedding generation."""
    print("\n" + "="*60)
    print("TEST 1: Embeddings (nomic-embed-text)")
    print("="*60)
    
    from friday.memory.embeddings import OllamaEmbeddings
    
    embeddings = OllamaEmbeddings()
    
    # Ensure model is pulled
    print("Ensuring nomic-embed-text model is available...")
    await embeddings.ensure_model()
    
    # Test single embedding
    text = "FRIDAY is a local-first voice assistant"
    vector = await embeddings.embed(text)
    
    print(f"✓ Generated embedding for: '{text}'")
    print(f"  Dimension: {len(vector)}")
    print(f"  First 5 values: {vector[:5]}")
    
    # Test batch
    texts = [
        "The weather is sunny today",
        "I have a meeting at 3pm",
        "Play some music"
    ]
    vectors = await embeddings.embed_batch(texts)
    print(f"✓ Generated {len(vectors)} batch embeddings")
    
    return True


async def test_vector_store():
    """Test vector store operations."""
    print("\n" + "="*60)
    print("TEST 2: Vector Store (Chroma)")
    print("="*60)
    
    from friday.memory.vector_store import VectorStore
    
    # Use test collection
    store = VectorStore(collection_name="test_friday_memories")
    await store.initialize()
    
    # Clear for clean test
    await store.clear()
    print(f"✓ Vector store initialized (collection: test_friday_memories)")
    
    # Upsert some memories
    memories = [
        ("My favorite color is blue", {"type": "preference"}),
        ("I work as a software engineer", {"type": "personal"}),
        ("I prefer early morning meetings", {"type": "preference"}),
        ("My dog is named Max", {"type": "personal"}),
        ("I use Python for most projects", {"type": "work"}),
    ]
    
    print("\nUpserting memories...")
    for text, meta in memories:
        doc_id = await store.upsert(text, meta)
        print(f"  ✓ Upserted: '{text[:40]}...' → {doc_id[:8]}")
    
    # Search
    print("\nSearching for 'favorite color preferences'...")
    results = await store.search("favorite color preferences", k=3)
    print(f"✓ Found {len(results)} results:")
    for r in results:
        # distance: lower is better for cosine (0 = exact match)
        print(f"  - [dist={r['distance']:.3f}] {r['text'][:50]}")
    
    # Get stats
    stats = await store.get_stats()
    print(f"\n✓ Vector store stats: {stats}")
    
    return True


async def test_agent_direct_response():
    """Test agent with direct response (no tool)."""
    print("\n" + "="*60)
    print("TEST 3: Agent - Direct Response")
    print("="*60)
    
    from friday.agent_graph import FridayAgentGraph, LANGGRAPH_AVAILABLE
    
    if not LANGGRAPH_AVAILABLE:
        print("⚠ LangGraph not installed - skipping")
        return False
    
    agent = FridayAgentGraph()
    await agent.initialize()
    
    query = "Hello! What are you?"
    print(f"User: {query}")
    
    response = await agent.run(query)
    print(f"FRIDAY: {response}")
    
    # Check session stats
    stats = agent.get_session_stats()
    print(f"✓ Session stats: {stats}")
    
    await agent.close()
    return True


async def test_agent_tool_call():
    """Test agent with tool calling."""
    print("\n" + "="*60)
    print("TEST 4: Agent - Tool Calling")
    print("="*60)
    
    from friday.agent_graph import FridayAgentGraph, LANGGRAPH_AVAILABLE
    
    if not LANGGRAPH_AVAILABLE:
        print("⚠ LangGraph not installed - skipping")
        return False
    
    agent = FridayAgentGraph()
    await agent.initialize()
    
    # Test weather tool
    query = "What's the weather like in New York City?"
    print(f"User: {query}")
    
    response = await agent.run(query)
    print(f"FRIDAY: {response}")
    
    await agent.close()
    return True


async def test_agent_calculator():
    """Test agent with calculator tool."""
    print("\n" + "="*60)
    print("TEST 5: Agent - Calculator Tool")
    print("="*60)
    
    from friday.agent_graph import FridayAgentGraph, LANGGRAPH_AVAILABLE
    
    if not LANGGRAPH_AVAILABLE:
        print("⚠ LangGraph not installed - skipping")
        return False
    
    agent = FridayAgentGraph()
    await agent.initialize()
    
    query = "What is 15 times 23 plus 100?"
    print(f"User: {query}")
    
    response = await agent.run(query)
    print(f"FRIDAY: {response}")
    
    await agent.close()
    return True


async def test_agent_memory_retrieval():
    """Test agent with memory retrieval."""
    print("\n" + "="*60)
    print("TEST 6: Agent - Memory Retrieval")
    print("="*60)
    
    from friday.agent_graph import FridayAgentGraph, LANGGRAPH_AVAILABLE
    
    if not LANGGRAPH_AVAILABLE:
        print("⚠ LangGraph not installed - skipping")
        return False
    
    agent = FridayAgentGraph()
    await agent.initialize()
    
    # Add some memories
    print("Adding memories to vector store...")
    await agent.add_memory("The user's birthday is on March 15th", {"type": "personal"})
    await agent.add_memory("User prefers dark mode in all applications", {"type": "preference"})
    await agent.add_memory("User has a meeting every Monday at 9am", {"type": "schedule"})
    print("✓ Added 3 memories")
    
    # Query that should trigger retrieval
    query = "What do you know about my preferences?"
    print(f"\nUser: {query}")
    
    response = await agent.run(query)
    print(f"FRIDAY: {response}")
    
    # Check vector stats
    vstats = await agent.get_vector_stats()
    print(f"\n✓ Vector store stats: {vstats}")
    
    await agent.close()
    return True


async def test_multi_turn_conversation():
    """Test multi-turn conversation."""
    print("\n" + "="*60)
    print("TEST 7: Multi-Turn Conversation")
    print("="*60)
    
    from friday.agent_graph import FridayAgentGraph, LANGGRAPH_AVAILABLE
    
    if not LANGGRAPH_AVAILABLE:
        print("⚠ LangGraph not installed - skipping")
        return False
    
    agent = FridayAgentGraph()
    await agent.initialize()
    
    conversations = [
        "My name is Alice",
        "What's my name?",
        "What time is it right now?",
    ]
    
    for query in conversations:
        print(f"\nUser: {query}")
        response = await agent.run(query)
        print(f"FRIDAY: {response}")
    
    await agent.close()
    return True


async def main():
    """Run all smoke tests."""
    print("\n" + "="*70)
    print("  FRIDAY Agent Graph - Smoke Tests")
    print("="*70)
    
    results = {}
    
    # Test embeddings
    try:
        results["embeddings"] = await test_embeddings()
    except Exception as e:
        print(f"✗ Embeddings test failed: {e}")
        results["embeddings"] = False
    
    # Test vector store
    try:
        results["vector_store"] = await test_vector_store()
    except Exception as e:
        print(f"✗ Vector store test failed: {e}")
        results["vector_store"] = False
    
    # Test agent direct response
    try:
        results["agent_direct"] = await test_agent_direct_response()
    except Exception as e:
        print(f"✗ Agent direct test failed: {e}")
        results["agent_direct"] = False
    
    # Test agent tool call
    try:
        results["agent_tool"] = await test_agent_tool_call()
    except Exception as e:
        print(f"✗ Agent tool test failed: {e}")
        results["agent_tool"] = False
    
    # Test calculator
    try:
        results["agent_calc"] = await test_agent_calculator()
    except Exception as e:
        print(f"✗ Agent calculator test failed: {e}")
        results["agent_calc"] = False
    
    # Test memory retrieval
    try:
        results["agent_memory"] = await test_agent_memory_retrieval()
    except Exception as e:
        print(f"✗ Agent memory test failed: {e}")
        results["agent_memory"] = False
    
    # Test multi-turn
    try:
        results["multi_turn"] = await test_multi_turn_conversation()
    except Exception as e:
        print(f"✗ Multi-turn test failed: {e}")
        results["multi_turn"] = False
    
    # Summary
    print("\n" + "="*70)
    print("  TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\n  Total: {passed}/{total} tests passed")
    print("="*70 + "\n")
    
    return passed == total


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
