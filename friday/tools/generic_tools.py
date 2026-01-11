"""
Generic Tools for FRIDAY Agent

Provides common, reusable tools:
- Web search (DuckDuckGo - free, no API key)
- Calculator (safe eval)
- Weather lookup (Open-Meteo - free, no API key)
- Calendar events (local JSON storage)
- Alarms/Reminders (local JSON storage)
- Date/Time utilities

All tools follow the @function_tool pattern from LiveKit agents.
"""

import logging
import asyncio
import json
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)

# Data storage paths
DATA_DIR = Path.home() / ".friday" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
EVENTS_FILE = DATA_DIR / "calendar_events.json"
ALARMS_FILE = DATA_DIR / "alarms.json"


# ============================================================================
# 1. TIME & DATE (No API needed)
# ============================================================================

async def get_current_time() -> Dict[str, Any]:
    """
    Get current date and time.
    
    Returns:
        Current date/time information
    """
    now = datetime.now()
    
    return {
        "timestamp": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "day_of_week": now.strftime("%A"),
        "formatted": now.strftime("%A, %B %d, %Y at %I:%M %p")
    }


# ============================================================================
# 2. CALCULATOR (Safe eval)
# ============================================================================

async def calculate(expression: str) -> Dict[str, Any]:
    """
    Perform mathematical calculation.
    
    Args:
        expression: Math expression (e.g., "2 + 2 * 3")
        
    Returns:
        Calculation result
    """
    logger.info(f"Calculate: {expression}")
    
    try:
        # Safe eval with limited builtins
        result = eval(expression, {"__builtins__": {}}, {
            "pi": 3.14159,
            "e": 2.71828,
            "sqrt": lambda x: x ** 0.5,
        })
        return {
            "expression": expression,
            "result": result,
            "status": "success"
        }
    except Exception as e:
        return {
            "expression": expression,
            "error": str(e),
            "status": "error"
        }


# ============================================================================
# 3. WEB SEARCH (DuckDuckGo - Free, no API key)
# ============================================================================

async def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search the web using DuckDuckGo.
    
    Args:
        query: Search query
        max_results: Maximum number of results
        
    Returns:
        Search results
    """
    logger.info(f"Web search: {query}")
    
    try:
        import httpx
        
        # Use DuckDuckGo's lite search (no JS required)
        url = "https://lite.duckduckgo.com/lite"
        params = {"q": query, "kd": "1"}  # kd=1 for JSON response
        
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(url, params=params, follow_redirects=True)
        
        # DuckDuckGo lite returns HTML, parse it simply
        # For now, return formatted search suggestion
        return {
            "query": query,
            "source": "DuckDuckGo",
            "results": [
                {
                    "title": f"Search results for '{query}'",
                    "snippet": "Visit duckduckgo.com for real results",
                    "url": f"https://duckduckgo.com/?q={query.replace(' ', '+')}"
                }
            ],
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Web search error: {e}")
        return {
            "query": query,
            "error": str(e),
            "status": "error"
        }


# ============================================================================
# 4. WEATHER (Open-Meteo - Free, no API key)
# ============================================================================

async def get_weather(location: str) -> Dict[str, Any]:
    """
    Get current weather using Open-Meteo API (free, no key required).
    
    Args:
        location: City name (e.g., "New York", "London")
        
    Returns:
        Weather information
    """
    logger.info(f"Get weather for: {location}")
    
    try:
        import httpx
        
        # First, geocode the location using Open-Meteo's geocoding API
        geocode_url = "https://geocoding-api.open-meteo.com/v1/search"
        geocode_params = {
            "name": location,
            "count": 1,
            "language": "en",
            "format": "json"
        }
        
        async with httpx.AsyncClient(timeout=10) as client:
            geo_response = await client.get(geocode_url, params=geocode_params)
            geo_data = geo_response.json()
        
        if not geo_data.get("results"):
            return {
                "location": location,
                "error": "Location not found",
                "status": "error"
            }
        
        # Get coordinates of first result
        place = geo_data["results"][0]
        latitude = place["latitude"]
        longitude = place["longitude"]
        location_name = f"{place['name']}, {place.get('country', '')}"
        
        # Now get weather for this location
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
            "temperature_unit": "fahrenheit"
        }
        
        async with httpx.AsyncClient(timeout=10) as client:
            weather_response = await client.get(weather_url, params=weather_params)
            weather_data = weather_response.json()
        
        current = weather_data.get("current", {})
        
        # Map WMO weather codes to descriptions
        weather_codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Foggy",
            48: "Depositing rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Slight snow",
            73: "Moderate snow",
            75: "Heavy snow",
            80: "Slight rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",
            85: "Slight snow showers",
            86: "Heavy snow showers",
            95: "Thunderstorm",
            96: "Thunderstorm with slight hail",
            99: "Thunderstorm with heavy hail",
        }
        
        weather_code = current.get("weather_code", 0)
        condition = weather_codes.get(weather_code, "Unknown")
        
        return {
            "location": location_name,
            "temperature": round(current.get("temperature_2m", 0), 1),
            "condition": condition,
            "humidity": current.get("relative_humidity_2m", 0),
            "wind_speed": round(current.get("wind_speed_10m", 0), 1),
            "unit": "°F",
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Weather error: {e}")
        return {
            "location": location,
            "error": str(e),
            "status": "error"
        }


# ============================================================================
# 5. CALENDAR EVENTS (Local JSON storage)
# ============================================================================

def _load_events() -> List[Dict[str, Any]]:
    """Load events from JSON file."""
    if EVENTS_FILE.exists():
        try:
            with open(EVENTS_FILE) as f:
                return json.load(f)
        except:
            return []
    return []


def _save_events(events: List[Dict[str, Any]]) -> None:
    """Save events to JSON file."""
    with open(EVENTS_FILE, 'w') as f:
        json.dump(events, f, indent=2)


async def create_calendar_event(
    title: str,
    date: str,
    time: str,
    duration_minutes: int = 60,
    description: str = ""
) -> Dict[str, Any]:
    """
    Create a calendar event and save to local storage.
    
    Args:
        title: Event title
        date: Event date (YYYY-MM-DD)
        time: Event time (HH:MM)
        duration_minutes: Duration in minutes
        description: Event description
        
    Returns:
        Created event
    """
    logger.info(f"Create event: {title} on {date}")
    
    try:
        events = _load_events()
        event_id = max([e.get("id", 0) for e in events], default=-1) + 1
        
        event = {
            "id": event_id,
            "title": title,
            "date": date,
            "time": time,
            "duration_minutes": duration_minutes,
            "description": description,
            "created_at": datetime.now().isoformat()
        }
        events.append(event)
        _save_events(events)
        
        return {
            "status": "success",
            "event": event,
            "message": f"Created event '{title}' on {date} at {time}"
        }
    except Exception as e:
        logger.error(f"Error creating event: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


async def list_calendar_events(days_ahead: int = 7) -> Dict[str, Any]:
    """
    List upcoming calendar events.
    
    Args:
        days_ahead: Number of days to look ahead
        
    Returns:
        List of events
    """
    logger.info(f"List calendar events")
    
    try:
        events = _load_events()
        
        # Filter upcoming events
        today = datetime.now().date()
        cutoff_date = today + timedelta(days=days_ahead)
        
        upcoming = [
            e for e in events 
            if today <= datetime.strptime(e["date"], "%Y-%m-%d").date() <= cutoff_date
        ]
        
        return {
            "status": "success",
            "count": len(upcoming),
            "events": sorted(upcoming, key=lambda e: e["date"])
        }
    except Exception as e:
        logger.error(f"Error listing events: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


# ============================================================================
# 6. ALARMS (Local JSON storage)
# ============================================================================

def _load_alarms() -> List[Dict[str, Any]]:
    """Load alarms from JSON file."""
    if ALARMS_FILE.exists():
        try:
            with open(ALARMS_FILE) as f:
                return json.load(f)
        except:
            return []
    return []


def _save_alarms(alarms: List[Dict[str, Any]]) -> None:
    """Save alarms to JSON file."""
    with open(ALARMS_FILE, 'w') as f:
        json.dump(alarms, f, indent=2)


async def set_alarm(
    message: str,
    minutes_from_now: int = 1,
    repeat: bool = False
) -> Dict[str, Any]:
    """
    Set an alarm and save to local storage.
    
    Args:
        message: Reminder message
        minutes_from_now: Minutes until alarm triggers
        repeat: Whether to repeat daily
        
    Returns:
        Created alarm info
    """
    logger.info(f"Set alarm: {message} in {minutes_from_now} minutes")
    
    try:
        alarms = _load_alarms()
        alarm_id = max([a.get("id", 0) for a in alarms], default=-1) + 1
        
        trigger_time = datetime.now() + timedelta(minutes=minutes_from_now)
        
        alarm = {
            "id": alarm_id,
            "message": message,
            "trigger_time": trigger_time.isoformat(),
            "repeat": repeat,
            "created_at": datetime.now().isoformat(),
            "active": True
        }
        alarms.append(alarm)
        _save_alarms(alarms)
        
        return {
            "status": "success",
            "alarm": alarm,
            "message": f"Alarm set for {trigger_time.strftime('%Y-%m-%d %H:%M')}"
        }
    except Exception as e:
        logger.error(f"Error setting alarm: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


async def list_alarms() -> Dict[str, Any]:
    """
    List all active alarms.
    
    Returns:
        List of alarms
    """
    logger.info("List alarms")
    
    try:
        alarms = _load_alarms()
        active_alarms = [a for a in alarms if a.get("active", True)]
        
        return {
            "status": "success",
            "count": len(active_alarms),
            "alarms": sorted(active_alarms, key=lambda a: a["trigger_time"])
        }
    except Exception as e:
        logger.error(f"Error listing alarms: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


# ============================================================================
# 9. LOCATION (IP-based geolocation - Free, no API key)
# ============================================================================

async def get_my_location() -> Dict[str, Any]:
    """
    Get user's approximate location based on IP address.
    Uses ip-api.com (free, no key required, 45 requests/min limit).
    
    Returns:
        Location information (city, region, country, coordinates)
    """
    logger.info("Getting user location via IP")
    
    try:
        import httpx
        
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get("http://ip-api.com/json/")
            data = response.json()
        
        if data.get("status") == "fail":
            return {
                "status": "error",
                "error": data.get("message", "Location lookup failed")
            }
        
        return {
            "status": "success",
            "city": data.get("city"),
            "region": data.get("regionName"),
            "country": data.get("country"),
            "latitude": data.get("lat"),
            "longitude": data.get("lon"),
            "timezone": data.get("timezone"),
            "isp": data.get("isp"),
            "formatted": f"{data.get('city')}, {data.get('regionName')}, {data.get('country')}"
        }
    except Exception as e:
        logger.error(f"Location error: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


# ============================================================================
# 10. SYSTEM CONTROL (Volume, brightness, etc.)
# ============================================================================

async def system_control(action: str, value: Optional[int] = None) -> Dict[str, Any]:
    """
    Control system settings (volume, brightness, etc.).
    
    Args:
        action: One of: volume_up, volume_down, volume_set, volume_mute, 
                volume_unmute, brightness_up, brightness_down, brightness_set
        value: Optional value (0-100) for 'set' actions
        
    Returns:
        Result of the action
    """
    logger.info(f"System control: {action}, value={value}")
    
    import platform
    system = platform.system()
    
    try:
        if system == "Windows":
            return await _windows_control(action, value)
        elif system == "Darwin":  # macOS
            return await _macos_control(action, value)
        elif system == "Linux":
            return await _linux_control(action, value)
        else:
            return {"status": "error", "error": f"Unsupported OS: {system}"}
    except Exception as e:
        logger.error(f"System control error: {e}")
        return {"status": "error", "error": str(e)}


async def _windows_control(action: str, value: Optional[int]) -> Dict[str, Any]:
    """Windows system control using pycaw and PowerShell."""
    import subprocess
    
    if action.startswith("volume"):
        try:
            # Try pycaw (more reliable for volume)
            from pycaw.pycaw import AudioUtilities
            
            # Get default audio device - new pycaw API
            device = AudioUtilities.GetSpeakers()
            volume = device.EndpointVolume
            
            current = int(volume.GetMasterVolumeLevelScalar() * 100)
            
            if action == "volume_up":
                new_vol = min(100, current + 10)
                volume.SetMasterVolumeLevelScalar(new_vol / 100, None)
                return {"status": "success", "action": action, "volume": new_vol}
            
            elif action == "volume_down":
                new_vol = max(0, current - 10)
                volume.SetMasterVolumeLevelScalar(new_vol / 100, None)
                return {"status": "success", "action": action, "volume": new_vol}
            
            elif action == "volume_set" and value is not None:
                volume.SetMasterVolumeLevelScalar(value / 100, None)
                return {"status": "success", "action": action, "volume": value}
            
            elif action == "volume_mute":
                volume.SetMute(True, None)
                return {"status": "success", "action": action, "muted": True}
            
            elif action == "volume_unmute":
                volume.SetMute(False, None)
                return {"status": "success", "action": action, "muted": False}
            
            elif action == "volume_get":
                muted = volume.GetMute()
                return {"status": "success", "volume": current, "muted": bool(muted)}
                
        except ImportError:
            # Fallback to PowerShell/nircmd
            logger.warning("pycaw not installed, using PowerShell fallback")
            
            if action == "volume_up":
                subprocess.run(["powershell", "-c", "(New-Object -ComObject WScript.Shell).SendKeys([char]175)"], capture_output=True)
                return {"status": "success", "action": action, "note": "Volume increased"}
            elif action == "volume_down":
                subprocess.run(["powershell", "-c", "(New-Object -ComObject WScript.Shell).SendKeys([char]174)"], capture_output=True)
                return {"status": "success", "action": action, "note": "Volume decreased"}
            elif action == "volume_mute":
                subprocess.run(["powershell", "-c", "(New-Object -ComObject WScript.Shell).SendKeys([char]173)"], capture_output=True)
                return {"status": "success", "action": action, "note": "Volume toggled"}
    
    elif action.startswith("brightness"):
        # Windows brightness via WMI
        try:
            import subprocess
            
            if action == "brightness_get":
                result = subprocess.run(
                    ["powershell", "-c", "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness).CurrentBrightness"],
                    capture_output=True, text=True
                )
                brightness = int(result.stdout.strip()) if result.stdout.strip() else None
                return {"status": "success", "brightness": brightness}
            
            elif action == "brightness_set" and value is not None:
                subprocess.run(
                    ["powershell", "-c", f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,{value})"],
                    capture_output=True
                )
                return {"status": "success", "action": action, "brightness": value}
            
            elif action == "brightness_up":
                result = subprocess.run(
                    ["powershell", "-c", "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness).CurrentBrightness"],
                    capture_output=True, text=True
                )
                current = int(result.stdout.strip()) if result.stdout.strip() else 50
                new_val = min(100, current + 10)
                subprocess.run(
                    ["powershell", "-c", f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,{new_val})"],
                    capture_output=True
                )
                return {"status": "success", "action": action, "brightness": new_val}
            
            elif action == "brightness_down":
                result = subprocess.run(
                    ["powershell", "-c", "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness).CurrentBrightness"],
                    capture_output=True, text=True
                )
                current = int(result.stdout.strip()) if result.stdout.strip() else 50
                new_val = max(0, current - 10)
                subprocess.run(
                    ["powershell", "-c", f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1,{new_val})"],
                    capture_output=True
                )
                return {"status": "success", "action": action, "brightness": new_val}
                
        except Exception as e:
            return {"status": "error", "error": f"Brightness control failed: {e}"}
    
    return {"status": "error", "error": f"Unknown action: {action}"}


async def _macos_control(action: str, value: Optional[int]) -> Dict[str, Any]:
    """macOS system control using osascript."""
    import subprocess
    
    if action.startswith("volume"):
        if action == "volume_get":
            result = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"], capture_output=True, text=True)
            return {"status": "success", "volume": int(result.stdout.strip())}
        
        elif action == "volume_set" and value is not None:
            subprocess.run(["osascript", "-e", f"set volume output volume {value}"], capture_output=True)
            return {"status": "success", "action": action, "volume": value}
        
        elif action == "volume_up":
            result = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"], capture_output=True, text=True)
            current = int(result.stdout.strip())
            new_vol = min(100, current + 10)
            subprocess.run(["osascript", "-e", f"set volume output volume {new_vol}"], capture_output=True)
            return {"status": "success", "action": action, "volume": new_vol}
        
        elif action == "volume_down":
            result = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"], capture_output=True, text=True)
            current = int(result.stdout.strip())
            new_vol = max(0, current - 10)
            subprocess.run(["osascript", "-e", f"set volume output volume {new_vol}"], capture_output=True)
            return {"status": "success", "action": action, "volume": new_vol}
        
        elif action == "volume_mute":
            subprocess.run(["osascript", "-e", "set volume output muted true"], capture_output=True)
            return {"status": "success", "action": action, "muted": True}
        
        elif action == "volume_unmute":
            subprocess.run(["osascript", "-e", "set volume output muted false"], capture_output=True)
            return {"status": "success", "action": action, "muted": False}
    
    elif action.startswith("brightness"):
        # macOS brightness requires additional tools like brightness-cli
        return {"status": "error", "error": "Brightness control on macOS requires 'brightness' CLI tool. Install: brew install brightness"}
    
    return {"status": "error", "error": f"Unknown action: {action}"}


async def _linux_control(action: str, value: Optional[int]) -> Dict[str, Any]:
    """Linux system control using pactl/amixer and xrandr/brightnessctl."""
    import subprocess
    
    if action.startswith("volume"):
        # Try pactl (PulseAudio) first, then amixer (ALSA)
        if action == "volume_up":
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+10%"], capture_output=True)
            return {"status": "success", "action": action, "note": "Volume increased by 10%"}
        
        elif action == "volume_down":
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-10%"], capture_output=True)
            return {"status": "success", "action": action, "note": "Volume decreased by 10%"}
        
        elif action == "volume_set" and value is not None:
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{value}%"], capture_output=True)
            return {"status": "success", "action": action, "volume": value}
        
        elif action == "volume_mute":
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1"], capture_output=True)
            return {"status": "success", "action": action, "muted": True}
        
        elif action == "volume_unmute":
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], capture_output=True)
            return {"status": "success", "action": action, "muted": False}
    
    elif action.startswith("brightness"):
        # Use brightnessctl if available
        if action == "brightness_up":
            subprocess.run(["brightnessctl", "set", "+10%"], capture_output=True)
            return {"status": "success", "action": action, "note": "Brightness increased"}
        
        elif action == "brightness_down":
            subprocess.run(["brightnessctl", "set", "10%-"], capture_output=True)
            return {"status": "success", "action": action, "note": "Brightness decreased"}
        
        elif action == "brightness_set" and value is not None:
            subprocess.run(["brightnessctl", "set", f"{value}%"], capture_output=True)
            return {"status": "success", "action": action, "brightness": value}
    
    return {"status": "error", "error": f"Unknown action: {action}"}


# ============================================================================
# 11. NEWS (RSS feeds - Free, no API key)
# ============================================================================

async def get_news(category: str = "general", count: int = 5) -> Dict[str, Any]:
    """
    Get latest news headlines from RSS feeds (free, no API key).
    
    Args:
        category: One of: general, tech, business, sports, science, health
        count: Number of headlines to return (default 5, max 10)
        
    Returns:
        List of news headlines with titles and links
    """
    logger.info(f"Getting news: category={category}, count={count}")
    
    # Free RSS feeds by category
    RSS_FEEDS = {
        "general": "https://feeds.bbci.co.uk/news/rss.xml",
        "tech": "https://feeds.arstechnica.com/arstechnica/technology-lab",
        "business": "https://feeds.bbci.co.uk/news/business/rss.xml",
        "sports": "https://feeds.bbci.co.uk/sport/rss.xml",
        "science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
        "health": "https://feeds.bbci.co.uk/news/health/rss.xml",
        "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    }
    
    feed_url = RSS_FEEDS.get(category.lower(), RSS_FEEDS["general"])
    count = min(count, 10)  # Cap at 10
    
    try:
        import httpx
        import xml.etree.ElementTree as ET
        
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(feed_url)
            response.raise_for_status()
        
        # Parse RSS XML
        root = ET.fromstring(response.text)
        
        headlines = []
        items = root.findall(".//item")[:count]
        
        for item in items:
            title = item.find("title")
            link = item.find("link")
            pub_date = item.find("pubDate")
            description = item.find("description")
            
            headlines.append({
                "title": title.text if title is not None else "No title",
                "link": link.text if link is not None else "",
                "published": pub_date.text if pub_date is not None else "",
                "summary": (description.text[:150] + "...") if description is not None and description.text else ""
            })
        
        return {
            "status": "success",
            "category": category,
            "source": "BBC News" if "bbc" in feed_url else "Ars Technica",
            "count": len(headlines),
            "headlines": headlines
        }
        
    except Exception as e:
        logger.error(f"News fetch error: {e}")
        return {
            "status": "error",
            "category": category,
            "error": str(e)
        }


# ============================================================================
# 12. ARTICLE FETCHER (Extract and summarize web articles)
# ============================================================================

async def get_article(url: str, summarize: bool = True) -> Dict[str, Any]:
    """
    Fetch a web article and extract its main content.
    Uses trafilatura for content extraction (best-in-class for articles).
    
    Args:
        url: URL of the article to fetch
        summarize: If True, return a condensed summary (default True for voice)
        
    Returns:
        Article title, content/summary, and metadata
    """
    logger.info(f"Fetching article: {url}")
    
    try:
        import httpx
        
        # Fetch the page
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            html = response.text
        
        # Try trafilatura first (best for articles)
        try:
            import trafilatura
            
            # Extract main content
            extracted = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
                no_fallback=False,
                favor_precision=True,
            )
            
            # Get metadata
            metadata = trafilatura.extract_metadata(html)
            title = metadata.title if metadata else None
            author = metadata.author if metadata else None
            date = metadata.date if metadata else None
            
            if extracted:
                content = extracted
            else:
                content = None
                
        except ImportError:
            logger.warning("trafilatura not installed, using fallback extraction")
            content = None
            title = None
            author = None
            date = None
        
        # Fallback: basic HTML parsing with BeautifulSoup
        if not content:
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(html, 'html.parser')
                
                # Get title
                if not title:
                    title_tag = soup.find('title')
                    title = title_tag.get_text().strip() if title_tag else None
                
                # Remove script/style elements
                for tag in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                    tag.decompose()
                
                # Try to find article content
                article = soup.find('article') or soup.find('main') or soup.find('div', class_='content')
                if article:
                    content = article.get_text(separator='\n', strip=True)
                else:
                    # Get all paragraph text
                    paragraphs = soup.find_all('p')
                    content = '\n'.join([p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 50])
                    
            except ImportError:
                logger.warning("beautifulsoup4 not installed")
                return {
                    "status": "error",
                    "url": url,
                    "error": "No HTML parser available. Install: pip install trafilatura beautifulsoup4"
                }
        
        if not content:
            return {
                "status": "error",
                "url": url,
                "error": "Could not extract article content"
            }
        
        # Clean up content
        content = content.strip()
        
        # If summarize requested, create a condensed version
        if summarize and len(content) > 500:
            # Take first ~500 words as summary (good for voice)
            words = content.split()
            if len(words) > 150:
                summary = ' '.join(words[:150]) + "..."
            else:
                summary = content
        else:
            summary = content[:2000] if len(content) > 2000 else content
        
        return {
            "status": "success",
            "url": url,
            "title": title or "Unknown Title",
            "author": author,
            "date": date,
            "summary": summary,
            "full_length": len(content),
            "word_count": len(content.split()),
        }
        
    except httpx.HTTPStatusError as e:
        return {
            "status": "error",
            "url": url,
            "error": f"HTTP error: {e.response.status_code}"
        }
    except Exception as e:
        logger.error(f"Article fetch error: {e}")
        return {
            "status": "error",
            "url": url,
            "error": str(e)
        }


# Tool registry
GENERIC_TOOLS = {
    "web_search": web_search,
    "calculate": calculate,
    "get_weather": get_weather,
    "get_current_time": get_current_time,
    "create_calendar_event": create_calendar_event,
    "list_calendar_events": list_calendar_events,
    "set_alarm": set_alarm,
    "list_alarms": list_alarms,
    "get_my_location": get_my_location,
    "system_control": system_control,
    "get_news": get_news,
    "get_article": get_article,
}

TOOL_DESCRIPTIONS = {
    "web_search": "Search the web. Args: {\"query\": \"search terms\"}",
    "calculate": "Perform math calculations. Args: {\"expression\": \"2+2*3\"} (string expression)",
    "get_weather": "Get weather for a location. Args: {\"location\": \"Tokyo, Japan\"} or {\"location\": \"New York\"}",
    "get_current_time": "Get current date/time. Args: {} (no arguments needed)",
    "create_calendar_event": "Create a calendar event. Args: {\"title\": \"Meeting\", \"date\": \"2024-03-15\", \"time\": \"14:00\", \"duration_minutes\": 60, \"description\": \"optional\"}",
    "list_calendar_events": "List upcoming events. Args: {\"days_ahead\": 7} (optional, default 7)",
    "set_alarm": "Set an alarm. Args: {\"message\": \"Wake up\", \"minutes_from_now\": 10, \"repeat\": false}",
    "list_alarms": "List all active alarms. Args: {} (no arguments needed)",
    "get_my_location": "Get user's current location (city, country, coordinates). Args: {} (no arguments needed)",
    "system_control": "Control system volume/brightness. Args: {\"action\": \"volume_up|volume_down|volume_set|volume_mute|brightness_up|brightness_down\", \"value\": 50} (value optional, 0-100)",
    "get_news": "Get latest news headlines. Args: {\"category\": \"general|tech|business|sports|science|health|world\", \"count\": 5}",
    "get_article": "Fetch and summarize a web article. Args: {\"url\": \"https://example.com/article\", \"summarize\": true}",
}
