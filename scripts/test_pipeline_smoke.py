import asyncio
from pathlib import Path
import logging

from friday.config import get_config, setup_logging
from friday.audio import SpeechToText, TextToSpeech
from friday.llm import OllamaLLM, HybridLLM
from friday.memory import SessionMemory
from friday.tools.generic_tools import (
    get_weather,
    calculate,
    web_search,
    create_calendar_event,
    list_calendar_events,
    set_alarm,
    list_alarms,
)


async def run_pipeline_smoke():
    """Full pipeline smoke test without user interaction.

    Steps:
    1) Initialize core components (LLM, STT, TTS, Memory)
    2) Run each tool with fixed inputs (no user interaction)
    3) Generate a response summary via LLM
    4) Synthesize response audio via TTS
    5) Output a concise report
    """

    cfg = get_config()
    logger = setup_logging(cfg)
    logger.setLevel(logging.INFO)

    print("\n=== FRIDAY Pipeline Smoke Test (no user interaction) ===")

    # Initialize components
    llm = HybridLLM(primary=OllamaLLM(cfg.ollama), secondary=None)
    stt = SpeechToText(cfg.stt)  # Included for completeness (not used here)
    tts = TextToSpeech(cfg.tts)
    memory = SessionMemory(max_tokens=cfg.memory.session_max_tokens)

    # 1) Tools
    print("\n-- Tools: deterministic checks --")

    weather = await get_weather("New York")
    print(f"weather: status={weather.get('status')} temp={weather.get('temperature')}°{weather.get('unit', '')} cond={weather.get('condition')}")

    calc = await calculate("3 * (4 + 5)")
    print(f"calculate: status={calc.get('status')} result={calc.get('result')}")

    search = await web_search("latest AI news")
    print(f"web_search: status={search.get('status')} source={search.get('source', 'n/a')}")

    evt_create = await create_calendar_event(
        title="Smoke Test Sync",
        date="2026-01-15",
        time="10:00",
        duration_minutes=30,
        description="Automated pipeline test",
    )
    print(f"create_calendar_event: status={evt_create.get('status')} id={evt_create.get('event', {}).get('id')}")

    evt_list = await list_calendar_events(days_ahead=365)
    print(f"list_calendar_events: status={evt_list.get('status')} count={evt_list.get('count')}")

    alarm_set = await set_alarm("Pipeline check", minutes_from_now=1, repeat=False)
    print(f"set_alarm: status={alarm_set.get('status')} id={alarm_set.get('alarm', {}).get('id')}")

    alarms = await list_alarms()
    print(f"list_alarms: status={alarms.get('status')} count={alarms.get('count')}")

    # 2) Build synthetic conversation context
    user_text = "Summarize weather and calendar status for the smoke test."
    memory.add_message("user", user_text)

    # Craft system prompt with tool outputs
    system_prompt = (
        "You are FRIDAY. Produce a concise status update using the provided tool data.\n"
        f"Weather: {weather}\n"
        f"Calc: {calc}\n"
        f"Search: {search}\n"
        f"Events: {evt_list}\n"
        f"Alarms: {alarms}\n"
    )

    # 3) LLM response
    llm_resp = await llm.generate(
        messages=memory.get_history(),
        system_prompt=system_prompt,
        max_tokens=256,
        temperature=cfg.ollama.temperature,
    )
    response_text = llm_resp.text.strip()
    memory.add_message("assistant", response_text)

    print("\n-- LLM Response --")
    print(response_text[:500])

    # 4) TTS synthesis
    audio = await tts.synthesize(response_text)
    audio_path = Path("pipeline_smoke_output.wav")
    import numpy as np

    (audio * 32767).astype(np.int16).tofile(audio_path)
    print(f"\nAudio synthesized to {audio_path} (len={len(audio)} samples)")

    # 5) Summary
    print("\n=== Smoke test completed ===")
    return {
        "tools": {
            "weather": weather,
            "calculate": calc,
            "search": search,
            "calendar_create": evt_create,
            "calendar_list": evt_list,
            "alarm_set": alarm_set,
            "alarms": alarms,
        },
        "llm_response": response_text,
        "audio_file": str(audio_path),
    }


if __name__ == "__main__":
    asyncio.run(run_pipeline_smoke())
