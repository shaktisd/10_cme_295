"""
FastAPI gateway that drives a Pi coding-agent subprocess via RPC
and exposes streamed chat over SSE.

Start:
    uvicorn ch0_pi_agent.agent:app --reload
  or (from inside ch0_pi_agent/):
    python agent.py
"""

import asyncio
import json
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# On Windows npm installs wrap binaries as .cmd files.
_PI_CMD = "pi.cmd" if sys.platform == "win32" else "pi"
_PI_ARGS = [
    "--mode", "rpc",
    "--provider", "ollama",
    #"--model", "gemma4:e4b-it-q4_K_M",
    "--model", "lfm2.5-thinking:latest",
    "--no-session",
]

# ---------------------------------------------------------------------------
# Pi subprocess management
# ---------------------------------------------------------------------------

_pi_proc: asyncio.subprocess.Process | None = None
_pi_lock = asyncio.Lock()


async def _spawn_pi() -> asyncio.subprocess.Process:
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW

    return await asyncio.create_subprocess_exec(
        _PI_CMD,
        *_PI_ARGS,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        # Pi can emit very large JSONL lines (agent_end, tool results, thinking blocks).
        # The default asyncio StreamReader limit is 64 KB; raise it to 256 MB.
        limit=256 * 1024 * 1024,
        **kwargs,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pi_proc
    _pi_proc = await _spawn_pi()
    yield
    if _pi_proc and _pi_proc.returncode is None:
        _pi_proc.terminate()
        try:
            await asyncio.wait_for(_pi_proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            _pi_proc.kill()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Pi Agent Gateway", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# SSE streaming helper
# ---------------------------------------------------------------------------

async def _sse_stream(message: str):
    """
    Send a prompt to the running Pi RPC process and yield SSE frames:
      data: {"type": "delta", "text": "..."}   – incremental text chunks
      data: {"type": "done"}                   – stream finished
      data: {"type": "error", "text": "..."}   – error frame
    """
    if _pi_proc is None or _pi_proc.returncode is not None:
        yield f"data: {json.dumps({'type': 'error', 'text': 'Pi process is not running'})}\n\n"
        return

    async with _pi_lock:
        req_id = uuid.uuid4().hex[:8]
        payload = json.dumps({"id": req_id, "type": "prompt", "message": message}) + "\n"

        try:
            _pi_proc.stdin.write(payload.encode())
            await _pi_proc.stdin.drain()
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'text': str(exc)})}\n\n"
            return

        # Read JSONL events from pi stdout until agent_end
        while True:
            try:
                raw = await asyncio.wait_for(
                    _pi_proc.stdout.readline(), timeout=120.0
                )
            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'type': 'error', 'text': 'Response timed out'})}\n\n"
                break

            if not raw:
                yield f"data: {json.dumps({'type': 'error', 'text': 'Pi process closed unexpectedly'})}\n\n"
                break

            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue

            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("type")

            if etype == "message_update":
                ae = event.get("assistantMessageEvent", {})
                ae_type = ae.get("type")
                if ae_type == "text_delta":
                    delta = ae.get("delta", "")
                    if delta:
                        yield f"data: {json.dumps({'type': 'delta', 'text': delta})}\n\n"
                elif ae_type == "thinking_delta":
                    delta = ae.get("delta", "")
                    if delta:
                        yield f"data: {json.dumps({'type': 'thinking', 'text': delta})}\n\n"

            elif etype == "agent_end":
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break

            elif etype == "response" and not event.get("success"):
                # Rejected prompt or parse error
                yield f"data: {json.dumps({'type': 'error', 'text': event.get('error', 'Command failed')})}\n\n"
                break


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/chat")
async def chat(req: ChatRequest):
    """Stream assistant response as Server-Sent Events."""
    return StreamingResponse(
        _sse_stream(req.message),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/new-session")
async def new_session():
    """Ask the Pi agent to start a fresh conversation session."""
    if _pi_proc is None or _pi_proc.returncode is not None:
        return {"success": False, "error": "Pi not running"}

    async with _pi_lock:
        _pi_proc.stdin.write((json.dumps({"type": "new_session"}) + "\n").encode())
        await _pi_proc.stdin.drain()

        # Drain events until we receive the new_session response
        while True:
            try:
                raw = await asyncio.wait_for(_pi_proc.stdout.readline(), timeout=10.0)
            except asyncio.TimeoutError:
                return {"success": False, "error": "Timed out waiting for new_session response"}

            if not raw:
                return {"success": False, "error": "Pi closed"}

            event = json.loads(raw.decode("utf-8", errors="replace"))
            if event.get("type") == "response" and event.get("command") == "new_session":
                return {"success": event.get("success", False)}


@app.get("/health")
async def health():
    alive = _pi_proc is not None and _pi_proc.returncode is None
    return {"pi_running": alive}


@app.post("/abort")
async def abort_generation():
    """Send an abort command to the Pi agent to stop the current operation."""
    if _pi_proc is None or _pi_proc.returncode is not None:
        return {"success": False, "error": "Pi not running"}
    try:
        # Write directly to stdin without acquiring the lock — abort is intentionally
        # sent while the streaming generator holds the lock and is reading stdout.
        _pi_proc.stdin.write((json.dumps({"type": "abort"}) + "\n").encode())
        await _pi_proc.stdin.drain()
        return {"success": True}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.get("/", response_class=HTMLResponse)
async def root():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
