# FRIDAY

Local-first voice AI assistant with optional cloud backends for STT/TTS/LLM.

Run it locally (recommended): microphone  STT  LLM  TTS  speaker.

## Quick Start

```bash
pip install -r requirements.txt

# In another terminal
ollama serve

python run_local.py
```

## What You Get

- Voice input/output (mic + speakers)
- Configurable backends:
    - STT: local (faster-whisper) or ElevenLabs / Deepgram
    - TTS: local (Piper) or ElevenLabs / OpenAI
    - LLM: Ollama (default) or OpenAI / Anthropic
- Tools: notes, weather, time, calendar, alarms, calculator, web search, IP-based location, RSS news, system controls
- Memory: session memory + optional vector store (Chroma)

## Configuration

Copy `.env.example` to `.env` and edit.

Common toggles:
- `LLM_PLATFORM=ollama|openai|anthropic`
- `STT_PLATFORM=local|elevenlabs|deepgram`
- `TTS_PLATFORM=local|elevenlabs|openai`

See [SETUP.md](SETUP.md) for full configuration (including API keys).

## Repo Layout

```
friday/          Core package
run_local.py     Local runner (recommended)
requirements.txt Python dependencies
.env.example     Example config (copy to .env)
```

## Security

Put secrets in `.env` (it is gitignored). If you ever pasted a real key into chat/logs, rotate it.

### Module Structure

```
friday/
├── agent.py                 # Main LiveKit agent orchestrator
├── config.py               # Centralized configuration
│
├── audio/
│   ├── stt.py             # Speech-to-Text (faster-whisper)
│   ├── tts.py             # Text-to-Speech (Piper)
│   └── vad.py             # Voice Activity Detection
│
├── llm/
│   ├── base.py            # Abstract LLM interface
│   └── ollama.py          # Ollama implementation (PRIMARY)
│
├── memory/
│   ├── session.py         # Conversation history (this session)
│   └── long_term.py       # Persistent semantic memory
│
└── tools/
    ├── base.py            # Tool framework (MCP-ready)
    └── notes.py           # Built-in note-taking tool
```

### Data Flow

```
LiveKit Audio Stream
        ↓
   VAD Filter (skip silence)
        ↓
STT (Whisper) → Text
        ↓
Session Memory + Long-Term Memory Retrieval
        ↓
LLM (Ollama) → Response
        ↓
TTS (Piper) → Audio
        ↓
LiveKit Audio Publish
```

## Key Design Decisions

### 1. Ollama as Primary LLM

**Why Ollama?**
- Runs 100% locally (no internet, no API keys)
- Supports open-source models (llama2, mistral, qwen2)
- Simple HTTP API
- Low resource requirements compared to other local LLM frameworks

**Future Fallback** (optional):
If Ollama is unavailable, architecture supports fallback to cloud APIs (OpenAI, Anthropic).
See `friday/llm/base.py` - `HybridLLM` class has TODO comments for fallback implementation.

```python
# Example: Future fallback configuration
self.llm = HybridLLM(
    primary=OllamaLLM(config),
    secondary=OpenAILLM(config),  # TODO: Implement when internet is available
)
```

### 2. Separated Memory Systems

**Session Memory** (RAM):
- Fast access
- Conversation context
- Auto-cleanup (token limit)
- Cleared when room closes

**Long-Term Memory** (Disk):
- Persistent across sessions
- Written only on user intent ("remember this")
- Semantic search-ready (vector DB compatible)
- Organized by category

### 3. Tool Framework (MCP-Ready)

Tools are callable functions the LLM can request:

```python
# Example: LLM requests note creation
await tools.execute_tool("create_note", 
    content="User prefers coffee at 8am",
    category="preferences"
)
```

Currently implemented: `NotesTool`
Future: Web search, calculator, file operations, reminders, etc.

## Usage Examples

### Example 1: Basic Conversation

```python
from friday.agent import FridayAgent
from friday.config import get_config

config = get_config()
agent = FridayAgent(context)

# User speaks: "What's the capital of France?"
response = await agent.on_message("What's the capital of France?")
# Response: "The capital of France is Paris..."

# Synthesize to audio
audio = await agent.synthesize_response(response)
```

### Example 2: Note-Taking (Tool Use)

```python
# User speaks: "Remember that I need to buy milk"
response = await agent.on_message("Remember that I need to buy milk")

# FRIDAY recognizes this and internally calls:
# await agent.tools.execute_tool("create_note", 
#     content="need to buy milk",
#     category="todo"
# )

# Response: "✓ Note saved: Remember that I need to buy milk"
```

### Example 3: Long-Term Memory Retrieval

```python
# Later session (tomorrow):
# FRIDAY retrieves relevant memories before LLM call
relevant_memories = await agent.long_term_memory.retrieve("what did I need to buy?")
# Returns: ["need to buy milk", ...]

# Context added to LLM prompt automatically
response = await agent.on_message("What did I need to buy yesterday?")
# Response: "Based on your notes, you needed to buy milk..."
```

## Configuration

All settings via environment variables or `friday/config.py`:

```python
from friday.config import get_config

config = get_config()

# LLM settings
config.ollama.model_name = "mistral"
config.ollama.temperature = 0.5

# Audio settings
config.stt.model_size = "small"
config.tts.model_name = "en_US-lessac-medium"

# Memory settings
config.memory.session_max_tokens = 2048
config.enable_long_term_memory = True
```

## Performance Tuning

### STT (Whisper)

```bash
# Trade quality for speed
export STT_MODEL_SIZE="tiny"      # Fastest (lower accuracy)
export STT_DEVICE="cpu"           # No GPU overhead

# Better quality (slower)
export STT_MODEL_SIZE="medium"
export STT_DEVICE="cuda"
```

### LLM (Ollama)

```bash
# Faster inference
ollama pull mistral               # Faster than llama2
export OLLAMA_MODEL="mistral"
export OLLAMA_TEMPERATURE="0.5"   # Lower = faster + more deterministic

# Better responses (slower)
ollama pull llama2:70b            # Larger model = better reasoning
```

### TTS (Piper)

```bash
# Piper is always fast (~100ms), but can adjust voice quality
export TTS_NOISE_SCALE="0.5"      # Lower = cleaner (higher = more natural)
export TTS_LENGTH_SCALE="0.8"     # Lower = faster speech
```

## Extensibility

### Adding a New Tool

```python
from friday.tools.base import BaseTool, ToolDefinition, ToolParameter

class CalculatorTool(BaseTool):
    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="calculate",
            description="Perform mathematical calculations",
            parameters=[
                ToolParameter(
                    name="expression",
                    type="string",
                    description="Math expression (e.g., '2+2*3')",
                    required=True,
                ),
            ],
        )
    
    async def execute(self, expression: str, **kwargs) -> str:
        try:
            result = eval(expression)  # In production, use safer evaluator
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {e}"

# Register
agent.tools.register(CalculatorTool())
```

### Adding Cloud LLM Fallback

```python
# In friday/llm/__init__.py or new file:

class OpenAILLM(BaseLLM):
    """Cloud fallback - only used if Ollama unavailable."""
    
    async def generate(self, messages, **kwargs):
        # Call OpenAI API
        pass

# In agent initialization:
from friday.llm import OllamaLLM, OpenAILLM, HybridLLM

agent.llm = HybridLLM(
    primary=OllamaLLM(config),
    secondary=OpenAILLM(os.getenv("OPENAI_API_KEY")),
)
```

### Improving Long-Term Memory (Vector DB)

Currently uses JSON (simple, works offline).
For semantic search, upgrade to:

```python
# Option 1: FAISS
from friday.memory.long_term import LongTermMemory

memory = LongTermMemory(
    db_path="data/memories.faiss",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
)

# Option 2: Chroma
# memory = LongTermMemory(db_type="chroma")
```

See TODO comments in `friday/memory/long_term.py` for implementation details.

## Troubleshooting

### "Ollama not found"

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# If not, start it:
ollama serve
```

### "Model not found"

```bash
# Download a model
ollama pull llama2
ollama list  # Check installed models
```

### "Whisper model failed"

```bash
# Check GPU availability
nvidia-smi  # If GPU error, fallback to CPU
export STT_DEVICE="cpu"

# Pre-download model
python -c "from faster_whisper import WhisperModel; WhisperModel('base')"
```

### "LiveKit connection failed"

```bash
# Check LiveKit is running
# Default dev setup: ws://localhost:7880

# For production, configure:
export LIVEKIT_URL="wss://your-livekit.com"
export LIVEKIT_API_KEY="your-key"
export LIVEKIT_API_SECRET="your-secret"
```

## Limitations & Future Work

### Current Limitations

- [ ] No streaming TTS (generates full response before speaking)
- [ ] Simple VAD (energy-based only, no ML)
- [ ] Long-term memory uses JSON (no vector search yet)
- [ ] Single-threaded LLM calls (no batching)
- [ ] No tool call parsing from LLM responses yet

### Roadmap

- [ ] Streaming STT/TTS (real-time responses)
- [ ] ML-based VAD (Silero, WebRTC)
- [ ] Vector DB integration (FAISS, Chroma)
- [ ] LLM tool calling via function definitions
- [ ] MCP (Model Context Protocol) server support
- [ ] Multi-room scaling
- [ ] Persistent session snapshots
- [ ] Analytics and usage tracking

## License

MIT License - See LICENSE file

## Contributing

Contributions welcome! Areas for help:
- [ ] Vector DB integration (FAISS/Chroma)
- [ ] Streaming implementations
- [ ] New tools (web search, calculator, etc.)
- [ ] Cloud LLM fallbacks
- [ ] Testing and benchmarks

## Support

Issues? Questions?

1. Check [Troubleshooting](#troubleshooting) section
2. Enable debug logging: `export LOG_LEVEL=DEBUG`
3. Open an issue with logs and config

## Acknowledgments

Built with:
- [LiveKit Agents](https://github.com/livekit/agents) - Real-time audio transport
- [faster-whisper](https://github.com/guillaumekln/faster-whisper) - STT
- [Ollama](https://ollama.ai/) - Local LLM
- [Piper](https://github.com/rhasspy/piper) - TTS
