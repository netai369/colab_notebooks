"""FastAPI proxy that exposes google.colab.ai as an OpenAI-compatible API.

Maintained at https://github.com/netai369/colab_notebooks - the Colab notebook
downloads and reloads this file, so code changes belong here, not in the notebook.
"""

import json
import threading
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from google.colab import ai

__version__ = "1.2.0"

HOST = "127.0.0.1"
PORT = 8000
DEFAULT_MODEL = "google/gemini-3.5-flash-lite"
API_KEY = ""
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 5
RATE_LIMIT_HINTS = (
    "429",
    "rate limit",
    "rate-limit",
    "quota",
    "resource_exhausted",
    "too many requests",
)

app = FastAPI(title="Colab AI OpenAI-compatible proxy")


def check_auth(authorization: Optional[str]) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def render_messages(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if role == "system":
            parts.append(f"System: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"User: {content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def resolve_model(model: Optional[str]) -> str:
    available = ai.list_models()
    if model in available:
        return model
    if DEFAULT_MODEL in available:
        print(f"Model '{model}' not available, falling back to '{DEFAULT_MODEL}'")
        return DEFAULT_MODEL
    return available[0]


REQUEST_LOG: List[Dict[str, Any]] = []


def log_event(**fields: Any) -> None:
    REQUEST_LOG.append({"time": time.strftime("%H:%M:%S"), **fields})
    if len(REQUEST_LOG) > 200:
        del REQUEST_LOG[:-200]


def is_rate_limit_error(message: str) -> bool:
    lowered = message.lower()
    return any(hint in lowered for hint in RATE_LIMIT_HINTS)


def call_colab(prompt: str, model: str, retries: int = MAX_RETRIES) -> str:
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            started = time.time()
            text = ai.generate_text(prompt, model_name=model)
            log_event(
                kind="completion",
                model=model,
                prompt_chars=len(prompt),
                seconds=round(time.time() - started, 1),
                attempt=attempt,
            )
            if not text or not text.strip():
                raise RuntimeError("Colab AI returned an empty response")
            return text
        except Exception as exc:
            last_error = exc
            log_event(
                kind="error",
                stream=False,
                model=model,
                prompt_chars=len(prompt),
                attempt=attempt,
                message=str(exc)[:300],
            )
            if attempt < retries:
                wait = RETRY_BASE_SECONDS * attempt if is_rate_limit_error(str(exc)) else 1
                time.sleep(wait)
    raise last_error


def stream_colab(prompt: str, model: str, retries: int = MAX_RETRIES):
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        yielded = False
        try:
            for piece in ai.generate_text(prompt, model_name=model, stream=True):
                if not piece:
                    continue
                if not yielded:
                    yielded = True
                    log_event(
                        kind="stream_start",
                        model=model,
                        prompt_chars=len(prompt),
                        attempt=attempt,
                    )
                yield piece
            return
        except Exception as exc:
            last_error = exc
            log_event(
                kind="error",
                stream=True,
                model=model,
                prompt_chars=len(prompt),
                attempt=attempt,
                message=str(exc)[:300],
            )
            if yielded:
                raise
            if attempt < retries:
                wait = RETRY_BASE_SECONDS * attempt if is_rate_limit_error(str(exc)) else 1
                time.sleep(wait)
    if last_error is not None:
        raise last_error


def error_response(message: str, status: int):
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": "api_error", "code": status}},
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/logs")
def logs():
    return {"entries": REQUEST_LOG[-50:]}


@app.get("/v1/models")
def v1_models(authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": now, "owned_by": "colab-ai"}
            for name in ai.list_models()
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Body must be valid JSON")

    messages = body.get("messages") or []
    if not messages:
        raise HTTPException(status_code=400, detail="'messages' is required")

    model = resolve_model(body.get("model"))
    prompt = render_messages(messages)

    if not body.get("stream", False):
        try:
            text = call_colab(prompt, model)
        except Exception as exc:
            return error_response(f"Colab AI error: {exc}", 502)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def sse():
        def chunk(delta: Dict[str, Any], finish: Optional[str] = None) -> str:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return json.dumps(payload)

        yield f"data: {chunk({'role': 'assistant'})}\n\n"
        try:
            for piece in stream_colab(prompt, model):
                if piece:
                    yield f"data: {chunk({'content': piece})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"
        yield f"data: {chunk({}, finish='stop')}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


_server: Optional[uvicorn.Server] = None
_server_thread: Optional[threading.Thread] = None


def start_server(host: Optional[str] = None, port: Optional[int] = None) -> str:
    global _server, _server_thread
    stop_server()
    host = host or HOST
    port = port or PORT
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    _server = uvicorn.Server(config)
    _server_thread = threading.Thread(target=_server.run, daemon=True)
    _server_thread.start()
    for _ in range(100):
        if _server.started:
            break
        time.sleep(0.1)
    if not _server.started:
        raise RuntimeError("Uvicorn did not start within 10 seconds")
    return f"http://{host}:{port}"


def stop_server() -> None:
    global _server, _server_thread
    if _server is not None:
        _server.should_exit = True
        if _server_thread is not None:
            _server_thread.join(timeout=5)
    _server = None
    _server_thread = None


def diagnose(base_url: str = "") -> Dict[str, str]:
    results: Dict[str, str] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=3) as resp:
            results["local_server"] = f"ok (HTTP {resp.status})"
    except Exception as exc:
        results["local_server"] = f"ERROR: {exc}"
    if base_url:
        target = base_url.rstrip("/") + "/healthz"
        try:
            with urllib.request.urlopen(target, timeout=15) as resp:
                results["base_url"] = f"ok (HTTP {resp.status})"
        except Exception as exc:
            results["base_url"] = f"ERROR: {type(exc).__name__}: {exc}"
    return results
