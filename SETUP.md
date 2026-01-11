# FRIDAY Setup

This guide focuses on installing FRIDAY and configuring which providers (local/cloud) to use.

## Prerequisites

- Python 3.10+
- A working microphone + speakers
- Ollama (recommended default LLM): https://ollama.ai

Optional:
- CUDA for faster local STT
- Cloud API keys (ElevenLabs / Deepgram / OpenAI / Anthropic)

## Install

```bash
pip install -r requirements.txt
```

## Start Ollama (default LLM)

```bash
ollama pull llama3.2:3b
ollama serve
```

## Run (local mode)

```bash
python run_local.py
```

## Configure via .env

Copy `.env.example` to `.env`.

Provider selection:
- `LLM_PLATFORM=ollama|openai|anthropic`
- `STT_PLATFORM=local|elevenlabs|deepgram`
- `TTS_PLATFORM=local|elevenlabs|openai`

API keys (only needed if you pick those platforms):
- `ELEVENLABS_API_KEY=...`
- `DEEPGRAM_API_KEY=...`
- `OPENAI_API_KEY=...`
- `ANTHROPIC_API_KEY=...`

Notes:
- Local STT uses faster-whisper (`STT_MODEL_SIZE`, `STT_DEVICE`, `STT_LANGUAGE`).
- ElevenLabs TTS is configured to request WAV output, so ffmpeg is not required.

## Memory (optional)

- Session memory is always on.
- Vector memory uses Chroma by default.
	- `VECTOR_ENABLED=true`
	- `CHROMA_PATH=...` (defaults to `~/.friday/vector/chroma_db`)
	- `EMBEDDING_MODEL=nomic-embed-text`

## Troubleshooting

- Ollama connection errors: ensure `ollama serve` is running and `OLLAMA_BASE_URL` matches.
- Slow local STT: try `STT_MODEL_SIZE=tiny` and/or `STT_DEVICE=cuda`.
- Audio device issues on Windows: verify microphone permissions and default input device.

## Developer pointers

- Config is in `friday/config.py`
- Tools are in `friday/tools/`
- Local runner entrypoint: `run_local.py`
