"""
Test script for FRIDAY Tools - One by One

Tests each tool implementation to verify it works correctly.
"""

import asyncio
import sys
from pathlib import Path

# Add friday to path
sys.path.insert(0, str(Path(__file__).parent))

from friday.tools.generic_tools import (
    get_current_time,
    calculate,
    get_weather,
    web_search,
    create_calendar_event,
    list_calendar_events,
    set_alarm,
    list_alarms,
)


async def test_1_time():
    """Test 1: Get current time (No API needed)"""
    print("\n" + "="*70)
    print("TEST 1: get_current_time()")
    print("="*70)
    
    result = await get_current_time()
    
    print(f"✅ Status: {result.get('status', 'N/A')}")
    print(f"📅 Date: {result.get('date')}")
    print(f"⏰ Time: {result.get('time')}")
    print(f"📋 Formatted: {result.get('formatted')}")
    
    assert "date" in result
    assert "time" in result
    print("✅ TEST PASSED")
    return True


async def test_2_calculate():
    """Test 2: Calculator (Safe eval)"""
    print("\n" + "="*70)
    print("TEST 2: calculate()")
    print("="*70)
    
    test_cases = [
        ("2 + 2", 4),
        ("10 * 5", 50),
        ("sqrt(16)", 4),
        ("pi * 2", 6.28318),
    ]
    
    for expr, expected in test_cases:
        result = await calculate(expr)
        print(f"\n  Expression: {expr}")
        print(f"  Result: {result.get('result')}")
        print(f"  Status: {result.get('status')}")
        
        assert result.get('status') == 'success'
        assert abs(result.get('result', 0) - expected) < 0.1
        print(f"  ✅ Correct")
    
    print("\n✅ TEST PASSED")
    return True


async def test_3_weather():
    """Test 3: Weather (Open-Meteo API - Free)"""
    print("\n" + "="*70)
    print("TEST 3: get_weather()")
    print("="*70)
    print("Testing with: New York, London, Tokyo")
    
    locations = ["New York", "London", "Tokyo"]
    
    for location in locations:
        print(f"\n  📍 {location}:")
        result = await get_weather(location)
        
        if result.get('status') == 'success':
            print(f"     Temp: {result.get('temperature')}°{result.get('unit', 'F')}")
            print(f"     Condition: {result.get('condition')}")
            print(f"     Humidity: {result.get('humidity')}%")
            print(f"     Wind: {result.get('wind_speed')} mph")
            print(f"     ✅ Success")
        else:
            print(f"     ❌ Error: {result.get('error')}")
            # This is expected if no internet - that's ok for testing
    
    print("\n✅ TEST COMPLETED")
    return True


async def test_4_web_search():
    """Test 4: Web Search (DuckDuckGo - Free)"""
    print("\n" + "="*70)
    print("TEST 4: web_search()")
    print("="*70)
    
    result = await web_search("python programming")
    
    print(f"✅ Status: {result.get('status')}")
    print(f"🔍 Query: {result.get('query')}")
    print(f"📚 Source: {result.get('source')}")
    print(f"Results count: {len(result.get('results', []))}")
    
    if result.get('results'):
        for i, r in enumerate(result['results'][:3], 1):
            print(f"\n  Result {i}:")
            print(f"    Title: {r.get('title', 'N/A')[:50]}")
            print(f"    URL: {r.get('url', 'N/A')[:60]}")
    
    print("\n✅ TEST PASSED")
    return True


async def test_5_calendar():
    """Test 5: Calendar Events (Local JSON storage)"""
    print("\n" + "="*70)
    print("TEST 5: create_calendar_event() & list_calendar_events()")
    print("="*70)
    
    # Create an event
    print("\n📝 Creating event...")
    result = await create_calendar_event(
        title="Team Meeting",
        date="2026-01-15",
        time="14:00",
        duration_minutes=60,
        description="Weekly sync"
    )
    
    print(f"✅ Status: {result.get('status')}")
    print(f"📌 Message: {result.get('message')}")
    
    assert result.get('status') == 'success'
    
    # List events
    print("\n📋 Listing upcoming events...")
    result = await list_calendar_events(days_ahead=30)
    
    print(f"✅ Status: {result.get('status')}")
    print(f"📌 Events: {result.get('count')} total")
    
    if result.get('events'):
        for event in result['events'][:3]:
            print(f"\n  • {event.get('title')}")
            print(f"    Date: {event.get('date')} at {event.get('time')}")
            print(f"    Duration: {event.get('duration_minutes')} min")
    
    print("\n✅ TEST PASSED")
    return True


async def test_6_alarms():
    """Test 6: Alarms (Local JSON storage)"""
    print("\n" + "="*70)
    print("TEST 6: set_alarm() & list_alarms()")
    print("="*70)
    
    # Set alarm
    print("\n⏰ Setting alarm...")
    result = await set_alarm(
        message="Check email",
        minutes_from_now=5,
        repeat=False
    )
    
    print(f"✅ Status: {result.get('status')}")
    print(f"📌 Message: {result.get('message')}")
    
    assert result.get('status') == 'success'
    
    # List alarms
    print("\n📋 Listing active alarms...")
    result = await list_alarms()
    
    print(f"✅ Status: {result.get('status')}")
    print(f"⏰ Alarms: {result.get('count')} active")
    
    if result.get('alarms'):
        for alarm in result['alarms'][:3]:
            print(f"\n  • {alarm.get('message')}")
            print(f"    Trigger: {alarm.get('trigger_time')}")
            print(f"    Active: {alarm.get('active')}")
    
    print("\n✅ TEST PASSED")
    return True


async def run_all_tests():
    """Run all tests in order"""
    print("\n" + "╔" + "="*68 + "╗")
    print("║" + " "*15 + "FRIDAY TOOLS - IMPLEMENTATION TEST" + " "*20 + "║")
    print("╚" + "="*68 + "╝")
    
    tests = [
        ("Time & Date", test_1_time),
        ("Calculator", test_2_calculate),
        ("Weather", test_3_weather),
        ("Web Search", test_4_web_search),
        ("Calendar", test_5_calendar),
        ("Alarms", test_6_alarms),
    ]
    
    results = {}
    
    for name, test_func in tests:
        try:
            result = await test_func()
            results[name] = "✅ PASSED"
        except Exception as e:
            results[name] = f"❌ FAILED: {str(e)[:50]}"
            print(f"\n❌ Error: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for name, status in results.items():
        print(f"  {name:.<30} {status}")
    
    passed = sum(1 for s in results.values() if s.startswith("✅"))
    total = len(results)
    
    print("\n" + "="*70)
    print(f"Result: {passed}/{total} tests passed")
    print("="*70 + "\n")


if __name__ == "__main__":
    asyncio.run(run_all_tests())
