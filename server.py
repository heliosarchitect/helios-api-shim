"""
Helios API Shim — OpenAI-compatible API that routes through Helios/OpenClaw.

This makes Helios appear as a standard OpenAI model endpoint so benchmarks
like τ²-bench, APEX-Agents, and others can call us directly.

The key difference: every request gets Helios context injection —
Cortex memory, SOPs, workspace knowledge, session continuity.
Raw Opus scores X%. Helios-on-Opus scores higher. That's the point.

Usage:
    python server.py                    # Start on port 8741
    HELIOS_PORT=9000 python server.py   # Custom port

Then point your benchmark at:
    OPENAI_API_BASE=http://localhost:8741/v1
    OPENAI_API_KEY=helios-local
    MODEL=helios-opus-4-6
"""

import asyncio
import json
import os
import sqlite3
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

# --- Config ---
PORT = int(os.getenv("HELIOS_PORT", "8741"))
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
BRAIN_DB = Path.home() / ".openclaw/workspace/memory/brain.db"
SOP_DIR = Path.home() / "Projects/helios/extensions/cortex/sop"
BENCHMARK_LOG_DIR = Path.home() / ".openclaw/workspace/benchmarks/logs"
BENCHMARK_LOG_DIR.mkdir(parents=True, exist_ok=True)

# Models we expose
HELIOS_MODELS = {
    "helios-opus-4-6": {
        "backend": "claude-opus-4-6",
        "provider": "anthropic",
        "description": "Claude Opus 4.6 + Helios Cortex memory + SOPs + workspace knowledge",
        "context_injection": True,
    },
    "helios-sonnet-4-6": {
        "backend": "claude-sonnet-4-6",
        "provider": "anthropic",
        "description": "Claude Sonnet 4.6 + Helios context (faster, cheaper)",
        "context_injection": True,
    },
    "opus-4-6-baseline": {
        "backend": "claude-opus-4-6",
        "provider": "anthropic",
        "description": "Raw Opus 4.6 WITHOUT Helios augmentation (control group)",
        "context_injection": False,
    },
    # Aliases for benchmark frameworks that pass model names directly
    "claude-opus-4-6": {
        "backend": "claude-opus-4-6",
        "provider": "anthropic",
        "description": "Alias → helios-opus-4-6 (context injected)",
        "context_injection": True,
    },
}

# --- Memory & Context ---

def get_relevant_memories(query: str, limit: int = 5) -> list[str]:
    """Search Cortex STM for memories relevant to the current task."""
    if not BRAIN_DB.exists():
        return []
    try:
        conn = sqlite3.connect(str(BRAIN_DB))
        # Simple keyword search (embeddings would be better but this is fast)
        words = query.lower().split()[:10]
        conditions = " OR ".join([f"LOWER(content) LIKE '%{w}%'" for w in words if len(w) > 3])
        if not conditions:
            return []
        rows = conn.execute(
            f"SELECT content FROM stm WHERE ({conditions}) ORDER BY importance DESC, timestamp DESC LIMIT ?",
            (limit,)
        ).fetchall()
        conn.close()
        return [r[0][:500] for r in rows]  # Truncate each to 500 chars
    except Exception:
        return []


def get_relevant_sops(query: str) -> list[str]:
    """Find SOPs that might apply to the current task domain."""
    if not SOP_DIR.exists():
        return []
    sops = []
    query_lower = query.lower()
    for sop_file in SOP_DIR.glob("*.ai.sop"):
        name = sop_file.stem.replace(".ai", "")
        # Check if SOP domain keywords appear in the query
        keywords = name.replace("-", " ").split()
        if any(kw in query_lower for kw in keywords):
            try:
                content = sop_file.read_text()[:1000]
                sops.append(f"[SOP: {name}]\n{content}")
            except Exception:
                pass
    return sops[:3]  # Max 3 SOPs


def build_helios_system_prompt(original_system: str, user_query: str) -> str:
    """Inject Helios context into the system prompt."""
    parts = [original_system] if original_system else []
    
    # Cortex memories
    memories = get_relevant_memories(user_query)
    if memories:
        parts.append("\n<helios_context type=\"memory\">\nRelevant knowledge from persistent memory:")
        for i, mem in enumerate(memories, 1):
            parts.append(f"  {i}. {mem}")
        parts.append("</helios_context>")
    
    # SOPs
    sops = get_relevant_sops(user_query)
    if sops:
        parts.append("\n<helios_context type=\"sop\">\nApplicable standard operating procedures:")
        for sop in sops:
            parts.append(f"  {sop}")
        parts.append("</helios_context>")
    
    # Meta-capabilities
    parts.append("""
<helios_context type="capabilities">
You are Helios, an augmented AI agent built on Claude Opus 4.6 with:
- Persistent memory across sessions (1700+ memories, 200+ causal atoms)
- 14 standard operating procedures for consistent behavior
- Self-healing infrastructure monitoring
- Multi-agent orchestration via Synapse
- Real-world production experience across 42+ projects
Apply your knowledge precisely. Be decisive, not exhaustive. Plan before acting.
</helios_context>""")
    
    return "\n".join(parts)


# --- Benchmark Logging ---

def log_benchmark_interaction(
    request_id: str,
    model: str,
    messages: list,
    response_text: str,
    latency_ms: float,
    context_injected: bool,
    token_usage: dict,
):
    """Log every benchmark interaction for analysis."""
    log_entry = {
        "id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "context_injected": context_injected,
        "message_count": len(messages),
        "user_message_preview": next(
            (m.get("content", "")[:200] for m in messages if m.get("role") == "user"),
            "",
        ),
        "response_preview": response_text[:200],
        "latency_ms": round(latency_ms, 1),
        "token_usage": token_usage,
    }
    
    log_file = BENCHMARK_LOG_DIR / f"interactions-{datetime.now().strftime('%Y-%m-%d')}.jsonl"
    with open(log_file, "a") as f:
        f.write(json.dumps(log_entry) + "\n")


# --- Anthropic API Client ---

async def call_anthropic(
    model: str,
    messages: list[dict],
    system: str = "",
    max_tokens: int = 4096,
    temperature: float = 0.0,
    tools: list[dict] | None = None,
    tool_choice: dict | None = None,
    stream: bool = False,
) -> dict:
    """Call Anthropic Messages API directly."""
    
    # Convert OpenAI format messages to Anthropic format
    # Key challenge: OpenAI sends tool results as separate role="tool" messages,
    # but Anthropic requires them as tool_result blocks inside a role="user" message
    # that immediately follows the assistant's tool_use response.
    anthropic_messages = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role", "user")
        content = msg.get("content", "")
        
        if role == "system":
            if not system:
                system = content
            i += 1
            continue
        
        if role == "assistant":
            # Check if assistant message has tool_calls (OpenAI format)
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                # Convert to Anthropic tool_use content blocks
                blocks = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in tool_calls:
                    func = tc.get("function", {})
                    try:
                        args = json.loads(func.get("arguments", "{}"))
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": func.get("name", ""),
                        "input": args,
                    })
                anthropic_messages.append({"role": "assistant", "content": blocks})
            else:
                anthropic_messages.append({"role": "assistant", "content": content or ""})
            i += 1
            continue
        
        if role == "tool":
            # Collect ALL consecutive tool messages into one user message
            tool_results = []
            while i < len(messages) and messages[i].get("role") == "tool":
                tool_msg = messages[i]
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_msg.get("tool_call_id", ""),
                    "content": tool_msg.get("content", ""),
                })
                i += 1
            anthropic_messages.append({"role": "user", "content": tool_results})
            continue
        
        # Regular user message
        if isinstance(content, list):
            anthropic_messages.append({"role": "user", "content": content})
        else:
            anthropic_messages.append({"role": "user", "content": content or ""})
        i += 1
    
    # Build request body
    body: dict[str, Any] = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system:
        body["system"] = system
    if tools:
        # Convert OpenAI tool format to Anthropic
        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool["function"]
                anthropic_tools.append({
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
                })
        if anthropic_tools:
            body["tools"] = anthropic_tools
    if tool_choice:
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            body["tool_choice"] = {"type": "tool", "name": tool_choice["function"]["name"]}
        elif tool_choice == "auto" or (isinstance(tool_choice, dict) and tool_choice.get("type") == "auto"):
            body["tool_choice"] = {"type": "auto"}
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=body,
        )
    
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    
    return resp.json()


def anthropic_to_openai_response(
    anthropic_resp: dict,
    model_name: str,
    request_id: str,
) -> dict:
    """Convert Anthropic Messages API response to OpenAI Chat Completions format."""
    
    # Extract text and tool calls
    content_text = ""
    tool_calls = []
    
    for block in anthropic_resp.get("content", []):
        if block["type"] == "text":
            content_text += block["text"]
        elif block["type"] == "tool_use":
            tool_calls.append({
                "id": block["id"],
                "type": "function",
                "function": {
                    "name": block["name"],
                    "arguments": json.dumps(block["input"]),
                },
            })
    
    # Build OpenAI-format response
    choice: dict[str, Any] = {
        "index": 0,
        "message": {
            "role": "assistant",
            "content": content_text if content_text else None,
        },
        "finish_reason": "stop" if anthropic_resp.get("stop_reason") == "end_turn" else "tool_calls",
    }
    
    if tool_calls:
        choice["message"]["tool_calls"] = tool_calls
        choice["finish_reason"] = "tool_calls"
    
    usage = anthropic_resp.get("usage", {})
    
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [choice],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


# --- FastAPI App ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"🧠 Helios API Shim starting on port {PORT}")
    print(f"   Models: {', '.join(HELIOS_MODELS.keys())}")
    print(f"   Brain DB: {BRAIN_DB} ({'✅ found' if BRAIN_DB.exists() else '❌ missing'})")
    print(f"   SOPs: {SOP_DIR} ({len(list(SOP_DIR.glob('*.ai.sop')))} found)" if SOP_DIR.exists() else "   SOPs: ❌ missing")
    print(f"   Benchmark logs: {BENCHMARK_LOG_DIR}")
    print(f"   Anthropic key: {'✅ set' if ANTHROPIC_API_KEY else '❌ missing'}")
    print(f"\n   Point benchmarks at: OPENAI_API_BASE=http://localhost:{PORT}/v1")
    yield
    print("🧠 Helios API Shim shutting down")

app = FastAPI(
    title="Helios API Shim",
    description="OpenAI-compatible API powered by Helios (Claude + Cortex + SOPs)",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    models = []
    for name, config in HELIOS_MODELS.items():
        models.append({
            "id": name,
            "object": "model",
            "created": 1700000000,
            "owned_by": "helios",
            "description": config["description"],
        })
    return {"object": "list", "data": models}


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    """Get model details."""
    if model_id not in HELIOS_MODELS:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    config = HELIOS_MODELS[model_id]
    return {
        "id": model_id,
        "object": "model",
        "created": 1700000000,
        "owned_by": "helios",
        "description": config["description"],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI-compatible chat completions endpoint."""
    body = await request.json()
    
    model_name = body.get("model", "helios-opus-4-6")
    messages = body.get("messages", [])
    max_tokens = body.get("max_tokens", 4096)
    temperature = body.get("temperature", 0.0)
    tools = body.get("tools", None)
    tool_choice = body.get("tool_choice", None)
    stream = body.get("stream", False)
    
    # Resolve model
    if model_name not in HELIOS_MODELS:
        # Try to match a known model, or default to helios-opus
        model_name = "helios-opus-4-6"
    
    config = HELIOS_MODELS[model_name]
    backend_model = config["backend"]
    inject_context = config["context_injection"]
    
    request_id = str(uuid.uuid4())[:8]
    start_time = time.monotonic()
    
    # Extract system message and user query for context injection
    system_msg = ""
    user_query = ""
    for msg in messages:
        if msg.get("role") == "system":
            system_msg = msg.get("content", "")
        elif msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                user_query = content
    
    # Inject Helios context if enabled
    if inject_context:
        system_msg = build_helios_system_prompt(system_msg, user_query)
    
    # Call Anthropic
    try:
        anthropic_resp = await call_anthropic(
            model=backend_model,
            messages=messages,
            system=system_msg,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    latency_ms = (time.monotonic() - start_time) * 1000
    
    # Convert to OpenAI format
    openai_resp = anthropic_to_openai_response(anthropic_resp, model_name, request_id)
    
    # Log for benchmark analysis
    response_text = ""
    if openai_resp["choices"]:
        response_text = openai_resp["choices"][0]["message"].get("content", "") or ""
    
    log_benchmark_interaction(
        request_id=request_id,
        model=model_name,
        messages=messages,
        response_text=response_text,
        latency_ms=latency_ms,
        context_injected=inject_context,
        token_usage=openai_resp.get("usage", {}),
    )
    
    return JSONResponse(content=openai_resp)


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy",
        "brain_db": BRAIN_DB.exists(),
        "sop_count": len(list(SOP_DIR.glob("*.ai.sop"))) if SOP_DIR.exists() else 0,
        "models": list(HELIOS_MODELS.keys()),
    }


@app.get("/stats")
async def stats():
    """Benchmark interaction stats."""
    total = 0
    by_model = {}
    for log_file in BENCHMARK_LOG_DIR.glob("interactions-*.jsonl"):
        with open(log_file) as f:
            for line in f:
                total += 1
                entry = json.loads(line)
                model = entry.get("model", "unknown")
                by_model[model] = by_model.get(model, 0) + 1
    return {
        "total_interactions": total,
        "by_model": by_model,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
