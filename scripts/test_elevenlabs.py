"""Test ElevenLabs TTS and ffmpeg separately."""
import os
import io
import asyncio
from dotenv import load_dotenv

load_dotenv()

print("=== Testing FFmpeg ===")
from pydub import AudioSegment
print(f"pydub converter: {AudioSegment.converter}")

import shutil
ffmpeg_path = shutil.which("ffmpeg")
print(f"ffmpeg in PATH: {ffmpeg_path}")

print("\n=== Testing ElevenLabs TTS API ===")
import httpx

async def test_tts():
    api_key = os.getenv("ELEVENLABS_API_KEY")
    print(f"API Key found: {bool(api_key)}")
    
    url = "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM"
    headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
    payload = {"text": "Hello, this is a test.", "model_id": "eleven_turbo_v2_5"}
    
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json=payload, headers=headers)
        print(f"API Response: {resp.status_code}")
        print(f"Content-Type: {resp.headers.get('content-type')}")
        print(f"Audio size: {len(resp.content)} bytes")
        return resp.content

mp3_data = asyncio.run(test_tts())

print("\n=== Testing MP3 Decode with pydub ===")
try:
    audio = AudioSegment.from_mp3(io.BytesIO(mp3_data))
    print(f"SUCCESS! Duration: {len(audio)}ms, Channels: {audio.channels}")
except Exception as e:
    print(f"FAILED with pydub: {e}")
    
    print("\n=== Trying soundfile instead ===")
    try:
        import soundfile as sf
        audio, sr = sf.read(io.BytesIO(mp3_data))
        print(f"SUCCESS with soundfile! Sample rate: {sr}")
    except Exception as e2:
        print(f"FAILED with soundfile: {e2}")
