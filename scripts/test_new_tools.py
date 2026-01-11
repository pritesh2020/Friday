"""Test new tools: location, news, system control."""
import asyncio
from friday.tools.generic_tools import get_my_location, get_news, system_control

async def test():
    print("=" * 50)
    print("Testing New Tools")
    print("=" * 50)
    
    # 1. Location
    print("\n1. GET MY LOCATION")
    print("-" * 30)
    loc = await get_my_location()
    if loc["status"] == "success":
        print(f"   ✓ City: {loc.get('city')}")
        print(f"   ✓ Region: {loc.get('region')}")
        print(f"   ✓ Country: {loc.get('country')}")
        print(f"   ✓ Coords: {loc.get('latitude')}, {loc.get('longitude')}")
        print(f"   ✓ Formatted: {loc.get('formatted')}")
    else:
        print(f"   ✗ Error: {loc.get('error')}")
    
    # 2. News
    print("\n2. GET NEWS (Tech)")
    print("-" * 30)
    news = await get_news("tech", 3)
    if news["status"] == "success":
        print(f"   ✓ Source: {news.get('source')}")
        print(f"   ✓ Headlines:")
        for h in news.get("headlines", []):
            print(f"      - {h['title'][:60]}...")
    else:
        print(f"   ✗ Error: {news.get('error')}")
    
    # 3. System Control - Volume
    print("\n3. SYSTEM CONTROL (Volume)")
    print("-" * 30)
    vol = await system_control("volume_get")
    if vol["status"] == "success":
        print(f"   ✓ Current volume: {vol.get('volume')}%")
        print(f"   ✓ Muted: {vol.get('muted')}")
    else:
        print(f"   ✗ Error: {vol.get('error')}")
    
    print("\n" + "=" * 50)
    print("All tools tested!")
    print("=" * 50)

if __name__ == "__main__":
    asyncio.run(test())
