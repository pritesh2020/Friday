"""
FRIDAY Agent Graph using LangGraph.

Implements a full agentic loop:
  ingest → retrieve → plan → [tool_exec]* → respond

Features:
- Short-term memory (SessionMemory)
- Long-term memory (Chroma vector store)
- Structured tool calling
- Multi-step planning with iteration cap
"""

import logging
import json
import asyncio
from typing import Dict, Any, List, Optional, TypedDict, Annotated, Literal
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Check if langgraph is available
try:
    from langgraph.graph import StateGraph, END
    from langgraph.graph.message import add_messages
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    END = None
    logger.warning("langgraph not installed. Run: pip install langgraph langchain-core")


# Import FRIDAY components
from friday.config import get_config, FridayConfig
from friday.llm import create_llm, HybridLLM
from friday.llm.base import Message
from friday.memory import SessionMemory
from friday.tools.generic_tools import GENERIC_TOOLS, TOOL_DESCRIPTIONS


# ============================================================================
# Decision Types (Phase 2: Explicit Agent Decisions)
# ============================================================================
from enum import Enum

class DecisionType(str, Enum):
    """Explicit agent decision types for inspectable/testable behavior."""
    RESPOND_DIRECT = "respond_direct"  # Answer without tools
    CALL_TOOL = "call_tool"            # Use a tool
    ASK_CLARIFY = "ask_clarify"        # Need more info from user
    FAIL_SAFE = "fail_safe"            # Error recovery


class MemoryAction(str, Enum):
    """Memory write governance (Phase 1: MemoryGate)."""
    STORE_FACT = "store_fact"          # Stable user fact
    STORE_PREFERENCE = "store_pref"    # User preference
    STORE_TASK = "store_task"          # Unresolved task/reminder
    SKIP = "skip"                       # Don't store (default)


class AgentState(TypedDict):
    """State passed through the graph nodes."""
    # Input
    user_message: str
    
    # Memory context
    session_history: List[Dict[str, str]]
    retrieved_context: List[Dict[str, Any]]
    
    # Planning
    plan: Optional[Dict[str, Any]]  # {"tool": "name", "args": {...}} or None
    tool_results: List[Dict[str, Any]]
    iteration: int
    forced_tool: bool  # True when we injected a heuristic tool call
    
    # Decision tracking (Phase 2)
    decision_type: Optional[str]    # DecisionType value
    decision_reason: Optional[str]  # Why this decision was made
    
    # Memory governance (Phase 1)
    memory_action: Optional[str]    # MemoryAction value
    memory_content: Optional[str]   # What to store (if any)
    
    # Output
    final_response: Optional[str]
    
    # Metadata
    error: Optional[str]


class FridayAgentGraph:
    """
    LangGraph-based agentic FRIDAY.
    
    Nodes:
    - ingest: Add message to session memory
    - retrieve: Semantic search in vector store
    - plan: LLM decides tool call or direct answer
    - tool_exec: Execute requested tool
    - respond: Generate final answer
    
    Usage:
        agent = FridayAgentGraph()
        await agent.initialize()
        response = await agent.run("What's the weather in NYC?")
    """
    
    def __init__(self, config: Optional[FridayConfig] = None):
        """
        Initialize agent graph.
        
        Args:
            config: Optional FridayConfig (uses default if not provided)
        """
        self.config = config or get_config()
        self._initialized = False
        
        # Components (initialized lazily)
        self._llm = None
        self._session_memory = None
        self._vector_store = None
        self._memory_manager = None
        self._graph = None
        self._compiled_graph = None
    
    async def initialize(self) -> None:
        """Initialize all components and compile the graph."""
        if self._initialized:
            return
        
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("langgraph not installed. Run: pip install langgraph langchain-core")
        
        logger.info("Initializing FridayAgentGraph...")
        
        # Initialize LLM (Factory based on config)
        primary_llm = create_llm(self.config)
        
        # Determine if we want hybrid fallback (e.g. OpenAI -> Ollama fallback)
        # For now, we trust the configured platform.
        self._llm = HybridLLM(primary=primary_llm, secondary=None)
        
        # Initialize session memory
        self._session_memory = SessionMemory(
            max_tokens=self.config.memory.session_max_tokens
        )
        
        # Initialize vector store (if enabled)
        if self.config.vector.enabled:
            from friday.memory.vector_store import VectorStore
            self._vector_store = VectorStore(
                persist_path=self.config.vector.chroma_path,
                collection_name=self.config.vector.collection_name,
                embedding_model=self.config.vector.embedding_model,
            )
            await self._vector_store.initialize()
            logger.info(f"Vector store initialized: {self._vector_store.count()} documents")

            # New governed memory manager (type-specific collections + filters)
            try:
                from friday.memory.manager import MemoryManager
                self._memory_manager = MemoryManager(
                    persist_path=self.config.vector.chroma_path,
                    embedding_model=self.config.vector.embedding_model,
                )
                logger.info("Governed MemoryManager initialized")
            except Exception as e:
                self._memory_manager = None
                logger.warning(f"MemoryManager unavailable (falling back to VectorStore): {e}")
        
        # Build and compile graph
        self._build_graph()
        
        self._initialized = True
        logger.info("FridayAgentGraph initialized")
    
    def _build_graph(self) -> None:
        """Build the LangGraph state graph."""
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("ingest", self._node_ingest)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("plan", self._node_plan)
        graph.add_node("tool_exec", self._node_tool_exec)
        graph.add_node("respond", self._node_respond)
        
        # Add edges
        graph.add_edge("ingest", "retrieve")
        graph.add_edge("retrieve", "plan")
        graph.add_conditional_edges(
            "plan",
            self._route_after_plan,
            {
                "tool_exec": "tool_exec",
                "respond": "respond",
            }
        )
        graph.add_conditional_edges(
            "tool_exec",
            self._route_after_tool,
            {
                "tool_exec": "tool_exec",  # Chained tool call
                "plan": "plan",  # Loop back for more tools
                "respond": "respond",  # Max iterations reached or forced tool
            }
        )
        graph.add_edge("respond", END)
        
        # Set entry point
        graph.set_entry_point("ingest")
        
        # Compile
        self._graph = graph
        self._compiled_graph = graph.compile()
        
        logger.debug("Graph compiled successfully")
    
    # -------------------------------------------------------------------------
    # Graph Nodes
    # -------------------------------------------------------------------------
    
    async def _node_ingest(self, state: AgentState) -> AgentState:
        """
        Ingest node: Add user message to session memory.
        """
        user_msg = state["user_message"]
        
        # Add to session memory
        self._session_memory.add_message("user", user_msg)
        
        # Get session history
        history = self._session_memory.get_history()
        
        logger.debug(f"Ingest: added message, history={len(history)} turns")
        
        return {
            **state,
            "session_history": history,
            "iteration": 0,
            "tool_results": [],
        }
    
    async def _node_retrieve(self, state: AgentState) -> AgentState:
        """
        Retrieve node: Search vector store for relevant context.
        """
        query = state["user_message"]
        retrieved = []

        # Prefer governed MemoryManager retrieval (mandatory filters per type)
        if self._memory_manager and self.config.vector.enabled:
            try:
                top_k = max(1, int(self.config.vector.top_k))
                # Single embedding call across all types (efficient)
                recs = await asyncio.to_thread(
                    self._memory_manager.query_memory_all_types,
                    query,
                    n_results_per_type=max(1, top_k // 5 + 1),
                )
                out = []
                for r in recs:
                    out.append({
                        "id": r.id,
                        "text": r.content,
                        "metadata": {
                            "type": r.type,
                            "source": r.source,
                            "confidence": r.confidence,
                            "status": r.status,
                            "locked": r.locked,
                            "version": r.version,
                            "parent_id": r.parent_id,
                            "created_at": r.created_at.isoformat(),
                            "last_used_at": r.last_used_at.isoformat() if r.last_used_at else None,
                            "tags": r.tags,
                        },
                        "distance": None,
                    })
                retrieved = out[:top_k]
                logger.debug(f"Retrieve(MemoryManager): found {len(retrieved)} memories")
            except Exception as e:
                logger.warning(f"MemoryManager retrieval failed: {e}")

        # Fallback to legacy VectorStore
        if not retrieved and self._vector_store and self.config.vector.enabled:
            try:
                results = await self._vector_store.search(query=query, k=self.config.vector.top_k)
                retrieved = results
                logger.debug(f"Retrieve(VectorStore): found {len(results)} relevant documents")
            except Exception as e:
                logger.warning(f"Vector search failed: {e}")
        
        return {
            **state,
            "retrieved_context": retrieved,
        }
    
    async def _node_plan(self, state: AgentState) -> AgentState:
        """
        Plan node: LLM decides whether to call a tool or respond directly.
        """
        # Build system prompt
        system_prompt = self._build_system_prompt(state)
        
        # Build messages for LLM - use Message objects
        messages = list(state["session_history"])  # Copy the list of Message objects
        
        # Add tool results if any
        if state["tool_results"]:
            tool_context = "\n".join([
                f"Tool '{r['tool']}' returned: {json.dumps(r['result'])}"
                for r in state["tool_results"]
            ])
            messages.append(Message(role="system", content=f"Previous tool results:\n{tool_context}"))
        
        try:
            response = await self._llm.generate(
                messages=messages,
                system_prompt=system_prompt,
                max_tokens=self.config.max_response_length,
                temperature=self.config.ollama.temperature,
            )
            
            draft = response.text.strip()
            logger.info(f"LLM raw output: {draft[:200]}...")
            
            # Try to parse as tool call
            plan = self._parse_tool_call(draft)
            
            if plan:
                logger.info(f"Plan: tool call to '{plan['tool']}'")
            else:
                logger.debug("Plan: direct response (no tool call)")

            # Heuristic fallback: if no plan, no prior tool, and tools are enabled, infer a tool call
            if not plan and self.config.enable_tools and not state.get("tool_results"):
                fallback_plan = self._heuristic_plan(state["user_message"])
                if fallback_plan:
                    logger.info(f"Fallback plan selected tool '{fallback_plan['tool']}'")
                    plan = fallback_plan
                    state = {**state, "forced_tool": True}
            
            # =========== Phase 2: Set explicit decision type ===========
            if plan:
                decision_type = DecisionType.CALL_TOOL.value
                decision_reason = f"Calling tool: {plan.get('tool')}"
            else:
                decision_type = DecisionType.RESPOND_DIRECT.value
                decision_reason = "Direct response, no tool needed"
            
            logger.info(f"Decision: {decision_type} | Reason: {decision_reason}")
            
            return {
                **state,
                "plan": plan,
                "decision_type": decision_type,
                "decision_reason": decision_reason,
                "final_response": None if plan else draft,
            }
        
        except Exception as e:
            logger.error(f"Plan node failed: {e}")
            return {
                **state,
                "plan": None,
                "decision_type": DecisionType.FAIL_SAFE.value,
                "decision_reason": f"Error: {str(e)}",
                "error": str(e),
                "final_response": "I encountered an error while processing your request.",
            }
    
    async def _node_tool_exec(self, state: AgentState) -> AgentState:
        """
        Tool execution node: Run the requested tool.
        Supports tool chaining via _next_tool field.
        """
        plan = state["plan"]
        
        if not plan:
            return state
        
        tool_name = plan.get("tool", "")
        args = plan.get("args", {})
        next_tool = plan.get("_next_tool")  # For tool chaining
        
        # Check if tool exists
        if tool_name not in GENERIC_TOOLS:
            result = {"status": "error", "error": f"Unknown tool: {tool_name}"}
        else:
            try:
                tool_fn = GENERIC_TOOLS[tool_name]
                result = await tool_fn(**args)
                logger.info(f"Tool '{tool_name}' executed successfully")
            except Exception as e:
                logger.error(f"Tool '{tool_name}' failed: {e}")
                result = {"status": "error", "error": str(e)}
        
        # Append to tool results
        tool_results = state["tool_results"].copy()
        tool_results.append({
            "tool": tool_name,
            "args": args,
            "result": result,
        })
        
        # Handle tool chaining - if _next_tool is specified and we got location, chain to weather
        next_plan = None
        if next_tool == "get_weather" and result.get("status") == "success":
            # Extract city from location result
            city = result.get("city") or result.get("location", {}).get("city")
            if city:
                next_plan = {"tool": "get_weather", "args": {"location": city}}
                logger.info(f"Chaining to get_weather for {city}")
        
        return {
            **state,
            "tool_results": tool_results,
            "iteration": state["iteration"] + 1,
            "plan": next_plan,  # Set next tool or None
            "forced_tool": True if next_plan else state.get("forced_tool", False),
        }
    
    async def _node_respond(self, state: AgentState) -> AgentState:
        """
        Respond node: Generate final answer (with tool results if any).
        """
        response = state.get("final_response", "")
        
        # If we already have a final response (direct answer from plan) and no tool results, use it
        if response and not state["tool_results"]:
            pass  # Keep existing response
        else:
            # Generate response incorporating tool results
            system_prompt = self._build_system_prompt(state, for_response=True)
            
            # Build messages: user message + tool results as context
            messages = [
                Message(role="user", content=state["user_message"])
            ]
            
            # Add tool results context as assistant message for context
            if state["tool_results"]:
                tool_context = "\n".join([
                    f"I used the {r['tool']} tool and got: {json.dumps(r['result'])}"
                    for r in state["tool_results"]
                ])
                messages.append(Message(
                    role="assistant",
                    content=f"Let me check that for you...\n{tool_context}"
                ))
                messages.append(Message(
                    role="user",
                    content="Please give me a natural conversational response based on those results."
                ))
            
            try:
                llm_response = await self._llm.generate(
                    messages=messages,
                    system_prompt=system_prompt,
                    max_tokens=self.config.max_response_length,
                    temperature=self.config.ollama.temperature,
                )
                response = llm_response.text.strip()
                
                # Fallbacks if LLM is empty or refused
                if (not response) and state["tool_results"]:
                    response = self._format_tool_result(state["tool_results"][-1])

                # If we forced a tool, prefer deterministic formatting to avoid refusals
                if state.get("forced_tool") and state["tool_results"]:
                    response = self._format_tool_result(state["tool_results"][-1])
                        
            except Exception as e:
                logger.error(f"Respond node failed: {e}")
                # Fallback to tool result if available
                if state["tool_results"]:
                    response = self._format_tool_result(state["tool_results"][-1])
                else:
                    response = "I apologize, but I encountered an error generating a response."
        
        # Add to session memory
        if response:
            self._session_memory.add_message("assistant", response)
        
        # =====================================================================
        # Memory Gate (Phase 1): Only store valuable memories
        # =====================================================================
        memory_action, memory_content = self._evaluate_memory_gate(
            user_msg=state["user_message"],
            assistant_response=response,
            tool_results=state.get("tool_results", []),
        )
        
        if self._vector_store and self.config.vector.enabled:
            if memory_action != MemoryAction.SKIP and memory_content:
                try:
                    stored = False

                    if self._memory_manager:
                        from friday.memory.models import MemoryRecord
                        from datetime import datetime, timezone

                        action_to_type = {
                            MemoryAction.STORE_FACT: "fact",
                            MemoryAction.STORE_PREFERENCE: "preference",
                            MemoryAction.STORE_TASK: "context",
                        }

                        mem_type = action_to_type.get(memory_action)
                        if mem_type:
                            rec = MemoryRecord(
                                id="",
                                content=memory_content,
                                type=mem_type,
                                source="agent",
                                confidence=0.7,
                                status="active",
                                locked=False,
                                version=1,
                                parent_id=None,
                                created_at=datetime.now(tz=timezone.utc),
                                last_used_at=None,
                                tags=["memory_gate"],
                            )
                            _ = await asyncio.to_thread(
                                self._memory_manager.add_memory,
                                rec,
                                requested_by="agent_graph",
                                reason="memory_gate",
                            )
                            stored = True
                            logger.info(f"MemoryGate: stored [{mem_type}] '{memory_content[:50]}...'")

                    if not stored:
                        await self._vector_store.upsert(
                            text=memory_content,
                            metadata={
                                "type": memory_action.value,
                                "source": "conversation",
                            },
                        )
                        logger.info(f"MemoryGate: stored (legacy) [{memory_action.value}] '{memory_content[:50]}...'")
                except Exception as e:
                    logger.warning(f"Failed to save to vector store: {e}")
            else:
                logger.debug(f"MemoryGate: skipped (action={memory_action.value})")
        
        logger.debug(f"Respond: {response[:100]}...")
        
        return {
            **state,
            "final_response": response,
        }

    def _format_tool_result(self, tool_result: Dict[str, Any]) -> str:
        """Format a tool result into a user-friendly string."""
        name = tool_result.get("tool", "tool")
        result = tool_result.get("result", {})

        # Handle errors
        if isinstance(result, dict) and result.get("status") == "error":
            return f"The {name} tool reported an error: {result.get('error', 'unknown error')}"

        # Tool-specific formatting
        if name == "calculate":
            expr = result.get("expression", "the calculation")
            val = result.get("result", "unknown")
            return f"The result of {expr} is {val}."

        if name == "get_current_time":
            formatted = result.get("formatted") or result.get("time") or result.get("timestamp")
            if formatted:
                return f"The current time is {formatted}."
            return json.dumps(result)

        if name == "get_weather":
            loc = result.get("location", "the location")
            temp = result.get("temperature")
            cond = result.get("condition")
            unit = result.get("unit", "°F")
            humidity = result.get("humidity")
            wind = result.get("wind_speed")
            if temp is not None and cond:
                resp = f"In {loc}, it's currently {temp}{unit} with {cond.lower()}."
                if humidity:
                    resp += f" Humidity is {humidity}%."
                if wind:
                    resp += f" Wind speed is {wind} mph."
                return resp
            return json.dumps(result)

        if name == "web_search":
            query = result.get("query", "")
            results = result.get("results", [])
            if results:
                return f"Here's what I found for '{query}': {results[0].get('snippet', 'No details available.')}"
            return f"I searched for '{query}' but didn't find specific results."

        if name == "list_calendar_events":
            events = result.get("events", [])
            count = result.get("count", 0)
            if count == 0:
                return "You have no upcoming events."
            event_list = ", ".join([e.get("title", "Untitled") for e in events[:3]])
            return f"You have {count} upcoming event(s): {event_list}."

        if name == "list_alarms":
            alarms = result.get("alarms", [])
            count = result.get("count", 0)
            if count == 0:
                return "You have no active alarms."
            return f"You have {count} active alarm(s)."

        if name == "get_my_location":
            formatted = result.get("formatted")
            if formatted:
                return f"You're currently in {formatted}."
            city = result.get("city")
            country = result.get("country")
            if city and country:
                return f"You're currently in {city}, {country}."
            return "I couldn't determine your location."

        if name == "system_control":
            action = result.get("action", "")
            if "volume" in action:
                vol = result.get("volume")
                if result.get("muted"):
                    return "Volume is now muted."
                if vol is not None:
                    return f"Volume set to {vol}%."
                return f"Volume {action.replace('volume_', '').replace('_', ' ')}."
            if "brightness" in action:
                bright = result.get("brightness")
                if bright is not None:
                    return f"Brightness set to {bright}%."
                return f"Brightness {action.replace('brightness_', '').replace('_', ' ')}."
            return result.get("note", "Done.")

        if name == "get_news":
            headlines = result.get("headlines", [])
            category = result.get("category", "general")
            if not headlines:
                return f"No {category} news available right now."
            # Just give top 3 titles for voice
            titles = [h.get("title", "") for h in headlines[:3]]
            return f"Top {category} headlines: {'. '.join(titles)}"

        if name == "get_article":
            title = result.get("title", "the article")
            summary = result.get("summary", "")
            word_count = result.get("word_count", 0)
            if summary:
                # Truncate for voice if too long
                if len(summary) > 500:
                    summary = summary[:500] + "..."
                return f"Article: {title}. {summary}"
            return f"I couldn't extract content from that article."

        # Default: return JSON
        return json.dumps(result)
    
    # -------------------------------------------------------------------------
    # Routing Functions
    # -------------------------------------------------------------------------
    
    def _route_after_plan(self, state: AgentState) -> Literal["tool_exec", "respond"]:
        """Route after plan node: tool_exec if tool call, else respond."""
        if state.get("plan"):
            return "tool_exec"
        return "respond"
    
    def _route_after_tool(self, state: AgentState) -> Literal["plan", "respond", "tool_exec"]:
        """Route after tool_exec: execute chained tool, loop back to plan, or go to respond."""
        # If there's a chained tool (from _next_tool), execute it directly
        if state.get("plan"):
            return "tool_exec"
        # If this was a heuristic-forced tool call, go straight to respond
        if state.get("forced_tool"):
            return "respond"
        if state["iteration"] >= self.config.max_tool_iterations:
            logger.info(f"Max tool iterations ({self.config.max_tool_iterations}) reached")
            return "respond"
        return "plan"  # Allow LLM to decide if more tools needed
    
    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------
    
    def _build_system_prompt(self, state: AgentState, for_response: bool = False) -> str:
        """Build system prompt with context."""
        prompt_parts = [
            "You are FRIDAY, a voice assistant. Rules:",
            "- Be concise: 1-2 sentences max unless asked for detail",
            "- Be direct: no filler like 'Great question!' or 'I'd be happy to'",
            "- Sound natural when spoken aloud - avoid lists, URLs, special chars",
            "- If unsure, say so briefly - don't make things up",
            "- Be warm but efficient, like a smart friend",
            "- Chain tools when needed: e.g., for 'weather here', first get_my_location then get_weather",
        ]
        
        # Add retrieved context
        if state.get("retrieved_context"):
            prompt_parts.append("\nContext from memory:")
            for doc in state["retrieved_context"][:3]:
                prompt_parts.append(f"- {doc.get('text', '')[:150]}")
        
        # Add tool instructions (only for planning, not for final response)
        if not for_response and self.config.enable_tools:
            prompt_parts.append("\nTools:")
            for name, desc in TOOL_DESCRIPTIONS.items():
                prompt_parts.append(f"- {name}: {desc}")
            
            prompt_parts.append(
                "\nTo use a tool, respond with ONLY: {\"tool\": \"name\", \"args\": {...}}"
                "\nFor normal chat, just respond naturally."
            )
        
        if for_response:
            prompt_parts.append(
                "\nGive the answer directly. No preamble."
            )
        
        return "\n".join(prompt_parts)

    def _heuristic_plan(self, user_message: str) -> Optional[Dict[str, Any]]:
        """Lightweight intent detection to force tool calls when LLM refuses.

        Covers common intents: time/date, weather, math. Returns None if no match.
        """
        text = user_message.lower()

        # Time intent
        if any(k in text for k in ["time", "date", "day of week", "day?"]):
            return {"tool": "get_current_time", "args": {}}

        # Weather intent
        if "weather" in text or "temperature" in text or "forecast" in text:
            import re
            
            # Check if user means "here" / "my location" - need to get location first
            here_keywords = ["here", "my location", "my city", "my area", "near me", "nearby", "current location", "where i am"]
            if any(k in text for k in here_keywords):
                # User wants weather for their location - get location first
                return {"tool": "get_my_location", "args": {}, "_next_tool": "get_weather"}
            
            location = None
            
            # Try patterns like "weather in Tokyo", "Tokyo weather", "temperature in NYC"
            # Pattern 1: "weather/temperature/forecast in <location>"
            for keyword in ["weather", "temperature", "forecast"]:
                pattern = rf'{keyword}\s+(?:in|at|for)\s+([\w\s,]+?)(?:\?|\.|$|\s+(?:today|tomorrow|now))'
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    location = match.group(1).strip()
                    break
            
            # Pattern 2: "<location> weather" (e.g., "Tokyo weather", "Bangalore weather")
            if not location:
                pattern = r'^([\w\s,]+?)\s+(?:weather|temperature|forecast)'
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    location = match.group(1).strip()
            
            # Pattern 3: "in <location>" anywhere
            if not location:
                for sep in [" in ", " at ", " for "]:
                    if sep in text:
                        after = text.split(sep, 1)[1]
                        # Clean up: remove trailing punctuation and weather-related words
                        location = re.sub(r'[?.,!]|\s*(weather|temperature|forecast|today|tomorrow|now).*$', '', after, flags=re.IGNORECASE).strip()
                        if location:
                            break
            
            # If no explicit location found, assume user wants local weather
            if not location or len(location) < 2:
                return {"tool": "get_my_location", "args": {}, "_next_tool": "get_weather"}
                
            return {"tool": "get_weather", "args": {"location": location}}

        # Math intent: look for digits with operators or math words
        math_keywords = ["plus", "minus", "times", "multiplied", "divided", "calculate", "what is", "how much"]
        has_numbers = any(c.isdigit() for c in text)
        has_math_word = any(k in text for k in math_keywords)
        has_operator = any(op in text for op in ["+", "-", "*", "/", "^"])
        
        if has_numbers and (has_math_word or has_operator):
            # Basic normalization
            import re
            expr = user_message.lower()
            # Remove question words
            for remove in ["what is", "what's", "calculate", "compute", "how much is", "?"]:
                expr = expr.replace(remove, "")
            # Replace math words with operators
            replacements = [
                ("plus", "+"),
                ("minus", "-"),
                ("times", "*"),
                ("multiplied by", "*"),
                (" x ", "*"),
                ("divided by", "/"),
                ("over", "/"),
                ("power of", "**"),
                ("^", "**"),
            ]
            for k, v in replacements:
                expr = expr.replace(k, v)
            # Clean up: keep only digits, operators, spaces, dots
            expr = re.sub(r'[^0-9+\-*/().\s]', '', expr).strip()
            if expr:
                return {"tool": "calculate", "args": {"expression": expr}}

        # Location intent
        location_keywords = [
            "my location", "where am i", "my city", "my country", 
            "what city", "current location", "nearby", "near me"
        ]
        if any(k in text for k in location_keywords):
            return {"tool": "get_my_location", "args": {}}

        # News intent
        news_keywords = ["news", "headlines", "latest news", "what's happening", "current events"]
        if any(k in text for k in news_keywords):
            category = "general"
            if "tech" in text or "technology" in text:
                category = "tech"
            elif "business" in text or "finance" in text or "economy" in text:
                category = "business"
            elif "sport" in text:
                category = "sports"
            elif "science" in text:
                category = "science"
            elif "health" in text or "medical" in text:
                category = "health"
            elif "world" in text or "international" in text:
                category = "world"
            return {"tool": "get_news", "args": {"category": category, "count": 5}}

        # System control - volume
        volume_up_keywords = ["volume up", "louder", "increase volume", "turn up volume", "raise volume"]
        volume_down_keywords = ["volume down", "quieter", "decrease volume", "turn down volume", "lower volume"]
        mute_keywords = ["mute", "silence", "shut up"]
        unmute_keywords = ["unmute", "turn sound on"]
        
        if any(k in text for k in volume_up_keywords):
            return {"tool": "system_control", "args": {"action": "volume_up"}}
        if any(k in text for k in volume_down_keywords):
            return {"tool": "system_control", "args": {"action": "volume_down"}}
        if any(k in text for k in unmute_keywords):  # Check unmute before mute
            return {"tool": "system_control", "args": {"action": "volume_unmute"}}
        if any(k in text for k in mute_keywords):
            return {"tool": "system_control", "args": {"action": "volume_mute"}}

        # System control - brightness
        brightness_up_keywords = ["brightness up", "brighter", "increase brightness"]
        brightness_down_keywords = ["brightness down", "dimmer", "decrease brightness", "dim screen"]
        
        if any(k in text for k in brightness_up_keywords):
            return {"tool": "system_control", "args": {"action": "brightness_up"}}
        if any(k in text for k in brightness_down_keywords):
            return {"tool": "system_control", "args": {"action": "brightness_down"}}

        # Article/URL intent - detect URLs and summarize requests
        import re
        url_pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'
        url_match = re.search(url_pattern, text)
        
        article_keywords = ["summarize", "summary", "read", "article", "what does", "tell me about"]
        has_article_keyword = any(k in text for k in article_keywords)
        
        if url_match:
            url = url_match.group()
            if not url.startswith('http'):
                url = 'https://' + url
            return {"tool": "get_article", "args": {"url": url, "summarize": True}}

        return None
    
    def _parse_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse a tool call from LLM output (handles embedded JSON in text)."""
        text = text.strip()
        
        # Try to parse entire text as JSON first
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "tool" in data and "args" in data:
                if isinstance(data["tool"], str) and isinstance(data["args"], dict):
                    return data
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON object from text (LLM may add preamble)
        import re
        json_match = re.search(r'\{[^{}]*"tool"[^{}]*"args"[^{}]*\{[^{}]*\}[^{}]*\}', text)
        if json_match:
            try:
                data = json.loads(json_match.group())
                if isinstance(data, dict) and "tool" in data and "args" in data:
                    if isinstance(data["tool"], str) and isinstance(data["args"], dict):
                        return data
            except json.JSONDecodeError:
                pass
        
        # Simpler pattern: find any JSON-like structure
        brace_start = text.find('{')
        if brace_start != -1:
            # Find matching close brace
            depth = 0
            for i, c in enumerate(text[brace_start:]):
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        json_str = text[brace_start:brace_start + i + 1]
                        try:
                            data = json.loads(json_str)
                            if isinstance(data, dict) and "tool" in data and "args" in data:
                                return data
                        except json.JSONDecodeError:
                            pass
                        break
        
        return None
    
    def _evaluate_memory_gate(
        self,
        user_msg: str,
        assistant_response: str,
        tool_results: List[Dict[str, Any]],
    ) -> tuple:
        """
        Phase 1: Memory Gate - Decide if and what to store.
        
        Only stores:
        - Stable user facts (name, location, job, etc.)
        - Repeated preferences
        - Unresolved tasks/reminders
        
        Returns:
            (MemoryAction, content_to_store or None)
        """
        text_lower = user_msg.lower()
        
        # === FACT DETECTION: User identity/profile info ===
        fact_patterns = [
            (r"my name is ([\w\s]+)", "User's name is {}"),
            (r"i'?m ([\w\s]+)", "User is {}"),  # "I'm John" or "Im a developer"
            (r"i live in ([\w\s,]+)", "User lives in {}"),
            (r"i work (?:at|for) ([\w\s]+)", "User works at {}"),
            (r"i'?m? from ([\w\s,]+)", "User is from {}"),
            (r"my (?:job|profession|occupation) is ([\w\s]+)", "User's job is {}"),
            (r"i am (\d+)(?: years old)?", "User is {} years old"),
            (r"my email is ([\w@.]+)", "User's email is {}"),
            (r"my birthday is ([\w\s,\d]+)", "User's birthday is {}"),
        ]
        
        import re
        for pattern, template in fact_patterns:
            match = re.search(pattern, text_lower)
            if match:
                content = template.format(match.group(1).strip())
                logger.debug(f"MemoryGate: detected FACT - {content}")
                return (MemoryAction.STORE_FACT, content)
        
        # === PREFERENCE DETECTION: User likes/dislikes ===
        preference_keywords = [
            "i prefer", "i like", "i love", "i hate", "i don't like",
            "i always", "i never", "i usually", "my favorite",
            "please always", "please never", "don't ever", "always use",
        ]
        
        for keyword in preference_keywords:
            if keyword in text_lower:
                # Store the full user statement as preference
                content = f"User preference: {user_msg.strip()}"
                logger.debug(f"MemoryGate: detected PREFERENCE")
                return (MemoryAction.STORE_PREFERENCE, content)
        
        # === TASK DETECTION: Reminders, todos, unresolved actions ===
        task_keywords = [
            "remind me", "don't forget", "todo", "to do", "to-do",
            "remember to", "i need to", "i have to", "i should",
            "schedule", "appointment", "meeting",
        ]
        
        for keyword in task_keywords:
            if keyword in text_lower:
                content = f"Task: {user_msg.strip()}"
                logger.debug(f"MemoryGate: detected TASK")
                return (MemoryAction.STORE_TASK, content)
        
        # === DEFAULT: Skip storage ===
        logger.debug("MemoryGate: no storage trigger detected, skipping")
        return (MemoryAction.SKIP, None)
    
    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------
    
    async def run(self, message: str) -> str:
        """
        Run the agent on a user message.
        
        Args:
            message: User input message
            
        Returns:
            Agent response string
        """
        if not self._initialized:
            await self.initialize()
        
        initial_state: AgentState = {
            "user_message": message,
            "session_history": [],
            "retrieved_context": [],
            "plan": None,
            "tool_results": [],
            "iteration": 0,
            "final_response": None,
            "error": None,
            "forced_tool": False,
            # Phase 2: Decision tracking
            "decision_type": None,
            "decision_reason": None,
            # Phase 1: Memory governance
            "memory_action": None,
            "memory_content": None,
        }
        
        try:
            # Run the graph
            final_state = await self._compiled_graph.ainvoke(initial_state)
            
            return final_state.get("final_response", "I couldn't generate a response.")
        
        except Exception as e:
            logger.error(f"Agent run failed: {e}")
            return f"I encountered an error: {str(e)}"
    
    async def add_memory(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Add a memory to the vector store.
        
        Args:
            text: Text to remember
            metadata: Optional metadata
            
        Returns:
            Document ID
        """
        if not self._initialized:
            await self.initialize()
        
        if not self._vector_store:
            raise RuntimeError("Vector store not enabled")
        
        if metadata is None:
            metadata = {}
        metadata["type"] = metadata.get("type", "memory")
        
        return await self._vector_store.upsert(text, metadata)
    
    async def search_memory(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Search the vector store.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of matching documents
        """
        if not self._initialized:
            await self.initialize()
        
        if not self._vector_store:
            return []
        
        return await self._vector_store.search(query, k=k)
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get session memory statistics."""
        if self._session_memory:
            return self._session_memory.get_stats()
        return {}
    
    async def get_vector_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        if self._vector_store:
            return await self._vector_store.get_stats()
        return {"enabled": False}
    
    async def clear_session(self) -> None:
        """Clear session memory."""
        if self._session_memory:
            self._session_memory.clear()
    
    async def close(self) -> None:
        """Cleanup resources."""
        logger.info("Closing FridayAgentGraph...")
        # Vector store persists automatically; nothing to close


# Convenience function
async def create_agent() -> FridayAgentGraph:
    """Create and initialize a FridayAgentGraph instance."""
    agent = FridayAgentGraph()
    await agent.initialize()
    return agent
