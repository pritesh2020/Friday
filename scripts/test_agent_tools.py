"""Quick agent test"""
import asyncio
import logging
logging.basicConfig(level=logging.INFO)

from friday.agent_graph import FridayAgentGraph

async def test():
    agent = FridayAgentGraph()
    await agent.initialize()
    print("\n" + "="*60)
    print("  FRIDAY Agent Tool Calling Test")
    print("="*60 + "\n")
    
    questions = [
        ("Time", "What time is it?"),
        ("Weather", "What's the weather in Tokyo?"),
        ("Math", "What is 123 times 456?"),
        ("General", "Hello, how are you?"),
    ]
    
    for label, q in questions:
        print(f"[{label}] User: {q}")
        r = await agent.run(q)
        print(f"FRIDAY: {r}\n")
        print("-" * 40)
    
    print("\n✓ All tests completed")

if __name__ == "__main__":
    asyncio.run(test())
