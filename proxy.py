"""
LLM Token Proxy — FastAPI application.

Routes OpenAI-compatible requests to the correct provider (OpenAI, Anthropic, Ollama),
enforces per-key rate limits, caches responses in Redis, tracks costs, and exposes
Prometheus metrics and an HTML dashboard.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from cache import CacheLayer
from pricing import calculate_cost

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

request_log: deque[dict[str, Any]] = deque(maxlen=1000)

# rate_limit_state[api_key] = {
#   "minute_requests": [timestamps],
#   "hour_tokens": int,
#   "hour_start": float,
# }
rate_limit_state: dict[str, dict[str, Any]] = defaultdict(
    lambda: {"minute_requests": [], "hour_tokens": 0, "hour_start": time.monotonic()}
)

# Prometheus-style in-memory counters
# metrics["requests"]["model||provider||cache_hit"] = count
# metrics["input_tokens"]["model"] = total
# metrics["output_tokens"]["model"] = total
# metrics["cost"]["model||project_id"] = total_usd
# metrics["latency"]["model"] = last_latency_seconds
metrics: dict[str, Any] = {
    "requests": defaultdict(float),
    "input_tokens": defaultdict(float),
    "output_tokens": defaultdict(float),
    "cost": defaultdict(float),
    "latency": defaultdict(float),
}

config: dict[str, Any] = {}
cache_layer: CacheLayer | None = None
log_file_path: Path = Path("requests.jsonl")


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    global config, cache_layer, log_file_path

    config = _load_config()

    redis_cfg = config.get("redis", {})
    redis_url = redis_cfg.get("url", "redis://localhost:6379")
    redis_ttl = int(redis_cfg.get("ttl_seconds", 3600))
    redis_enabled = bool(redis_cfg.get("enabled", True))

    if redis_enabled:
        cache_layer = CacheLayer(redis_url, redis_ttl)

    log_cfg = config.get("logging", {})
    log_file_path = Path(log_cfg.get("file", "requests.jsonl"))

    yield
    # No async resources to clean up


app = FastAPI(
    title="LLM Token Proxy",
    description="Cost-aware caching proxy for OpenAI, Anthropic, and Ollama",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _load_config() -> dict[str, Any]:
    """Load config.yaml, expanding ${ENV_VAR} placeholders."""
    config_path = Path("config.yaml")
    if not config_path.exists():
        return {}

    with open(config_path, encoding="utf-8") as f:
        raw = f.read()

    def _expand(match: re.Match[str]) -> str:  # type: ignore[type-arg]
        return os.environ.get(match.group(1), match.group(0))

    raw = re.sub(r"\$\{([^}]+)\}", _expand, raw)
    return yaml.safe_load(raw) or {}


# ---------------------------------------------------------------------------
# Provider routing
# ---------------------------------------------------------------------------


class ProviderRouter:
    """Maps model names to provider names and retrieves connection config."""

    def route(self, model: str) -> str:
        """Return ``'anthropic'``, ``'openai'``, or ``'ollama'``."""
        if model.startswith("claude"):
            return "anthropic"
        if model.startswith(("gpt-", "o1-", "o3-", "o4-")):
            return "openai"
        return "ollama"

    def get_client_config(self, provider: str) -> dict[str, str]:
        """Return ``base_url`` and ``api_key`` for the given provider."""
        providers_cfg = config.get("providers", {})
        if provider == "anthropic":
            return {
                "base_url": providers_cfg.get("anthropic", {}).get(
                    "base_url", "https://api.anthropic.com"
                ),
                "api_key": (
                    providers_cfg.get("anthropic", {}).get("api_key")
                    or os.environ.get("ANTHROPIC_API_KEY", "")
                ),
            }
        if provider == "openai":
            return {
                "base_url": providers_cfg.get("openai", {}).get(
                    "base_url", "https://api.openai.com/v1"
                ),
                "api_key": (
                    providers_cfg.get("openai", {}).get("api_key")
                    or os.environ.get("OPENAI_API_KEY", "")
                ),
            }
        # ollama
        return {
            "base_url": providers_cfg.get("ollama", {}).get(
                "base_url", "http://localhost:11434"
            ),
            "api_key": "",
        }

    def get_fallback(self, provider: str) -> str | None:
        """Return configured fallback provider name, or ``None``."""
        return config.get("providers", {}).get(provider, {}).get("fallback")


router = ProviderRouter()


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def _check_rate_limit(api_key: str, estimated_tokens: int) -> tuple[bool, str]:
    """
    Token-bucket style rate limiting.

    Limits:
    - 60 requests per sliding 60-second window
    - 100 000 tokens per hour

    Returns:
        Tuple of (allowed: bool, reason: str).
    """
    rate_cfg = config.get("rate_limiting", {})
    max_rpm: int = int(rate_cfg.get("requests_per_minute", 60))
    max_tph: int = int(rate_cfg.get("tokens_per_hour", 100_000))

    now = time.monotonic()
    state = rate_limit_state[api_key]

    # Slide the minute window
    state["minute_requests"] = [t for t in state["minute_requests"] if t > now - 60]

    # Reset hourly counter
    if now - state["hour_start"] > 3600:
        state["hour_tokens"] = 0
        state["hour_start"] = now

    if len(state["minute_requests"]) >= max_rpm:
        return False, f"Rate limit: {max_rpm} requests/minute exceeded"

    if state["hour_tokens"] + estimated_tokens > max_tph:
        return False, f"Rate limit: {max_tph} tokens/hour exceeded"

    state["minute_requests"].append(now)
    state["hour_tokens"] += estimated_tokens
    return True, ""


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


def _count_tokens(text: str) -> int:
    """Approximate token count: tokens ≈ words × 1.3."""
    return int(len(text.split()) * 1.3)


def _count_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Sum approximate token counts across all messages."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += _count_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += _count_tokens(block.get("text", ""))
    return total


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _mask_api_key(api_key: str) -> str:
    """Mask API key: show first 8 and last 4 characters."""
    if len(api_key) <= 12:
        return "***"
    return api_key[:8] + "..." + api_key[-4:]


def _log_request(record: dict[str, Any]) -> None:
    """Append a request record to the in-memory log and JSONL file."""
    request_log.append(record)

    # Update Prometheus counters
    model = record.get("model", "unknown")
    provider = record.get("provider", "unknown")
    cache_hit = str(record.get("cache_hit", False)).lower()
    project_id = record.get("project_id", "default")

    metrics["requests"][f"{model}||{provider}||{cache_hit}"] += 1
    metrics["input_tokens"][model] += record.get("input_tokens", 0)
    metrics["output_tokens"][model] += record.get("output_tokens", 0)
    metrics["cost"][f"{model}||{project_id}"] += record.get("cost", 0.0)
    if record.get("latency_ms"):
        metrics["latency"][model] = record["latency_ms"] / 1000.0

    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Provider HTTP clients
# ---------------------------------------------------------------------------


async def _forward_openai(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Forward a chat completion request to the OpenAI API."""
    payload: dict[str, Any] = {"model": model, "messages": messages, **extra}
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()  # type: ignore[return-value]


async def _forward_anthropic(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    """
    Forward a chat completion to the Anthropic API and convert the
    response to OpenAI format.
    """
    # Separate system message from the rest
    system_msg = ""
    user_messages: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            system_msg = str(msg.get("content", ""))
        else:
            user_messages.append(msg)

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": extra.get("max_tokens", 4096),
        "messages": user_messages,
    }
    if system_msg:
        payload["system"] = system_msg
    if "temperature" in extra:
        payload["temperature"] = extra["temperature"]

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{base_url}/v1/messages",
            json=payload,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()

    # Convert Anthropic → OpenAI format
    content_text = "".join(
        block.get("text", "")
        for block in data.get("content", [])
        if block.get("type") == "text"
    )
    usage = data.get("usage", {})
    return {
        "id": f"chatcmpl-{data.get('id', uuid.uuid4().hex[:16])}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content_text},
                "finish_reason": data.get("stop_reason", "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


async def _forward_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    """
    Forward a chat completion to Ollama (converting to/from its API format)
    and return an OpenAI-compatible response.
    """
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if "temperature" in extra:
        payload["options"] = {"temperature": extra["temperature"]}

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            f"{base_url}/api/chat",
            json=payload,
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()

    content = data.get("message", {}).get("content", "")
    prompt_text = " ".join(str(m.get("content", "")) for m in messages)
    prompt_tokens = _count_tokens(prompt_text)
    completion_tokens = _count_tokens(content)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def _call_provider(
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch to the correct provider client function."""
    cfg = router.get_client_config(provider)
    if provider == "openai":
        return await _forward_openai(cfg["base_url"], cfg["api_key"], model, messages, extra)
    if provider == "anthropic":
        return await _forward_anthropic(cfg["base_url"], cfg["api_key"], model, messages, extra)
    return await _forward_ollama(cfg["base_url"], model, messages, extra)


async def _call_with_fallback(
    primary: str,
    model: str,
    messages: list[dict[str, Any]],
    extra: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """
    Try the primary provider, then the configured fallback.

    Returns:
        Tuple of (response_dict, actual_provider_used).
    """
    try:
        result = await _call_provider(primary, model, messages, extra)
        return result, primary
    except Exception as primary_err:
        fallback = router.get_fallback(primary)
        if not fallback:
            raise

        fallback_model = "llama3.2" if fallback == "ollama" else model
        try:
            result = await _call_provider(fallback, fallback_model, messages, extra)
            return result, fallback
        except Exception as fallback_err:
            raise RuntimeError(
                f"Primary ({primary}) failed: {primary_err}. "
                f"Fallback ({fallback}) also failed: {fallback_err}"
            ) from fallback_err


# ---------------------------------------------------------------------------
# Route helpers
# ---------------------------------------------------------------------------


def _build_error_record(
    api_key: str,
    model: str,
    project_id: str,
    provider: str,
    start_time: float,
    error: str,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "api_key": _mask_api_key(api_key),
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost": 0.0,
        "latency_ms": int((time.monotonic() - start_time) * 1000),
        "cache_hit": False,
        "project_id": project_id,
        "provider": provider,
        "success": False,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    """
    OpenAI-compatible chat completions endpoint.

    Handles rate limiting, cache lookup, provider routing with fallback,
    cost tracking, and response caching.
    """
    start_time = time.monotonic()

    try:
        body: dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

    model: str = body.get("model", "gpt-4o-mini")
    messages: list[dict[str, Any]] = body.get("messages", [])
    project_id: str = request.headers.get("X-Project-ID", "default")

    auth_header = request.headers.get("Authorization", "")
    api_key = auth_header.removeprefix("Bearer ").strip() or "anonymous"

    # Strip non-forwarding params; don't forward streaming requests (unsupported)
    extra = {k: v for k, v in body.items() if k not in ("model", "messages", "stream")}

    # Rate limiting
    estimated_tokens = _count_messages_tokens(messages)
    allowed, reason = _check_rate_limit(api_key, estimated_tokens)
    if not allowed:
        raise HTTPException(status_code=429, detail=reason)

    provider = router.route(model)

    # Cache check
    cache_key: str | None = None
    if cache_layer and cache_layer.is_available():
        cache_key = cache_layer.make_cache_key(
            provider,
            model,
            messages,
            {k: v for k, v in extra.items() if k in ("temperature", "max_tokens")},
        )
        cached = cache_layer.get(cache_key)
        if cached is not None:
            usage = cached.get("usage", {})
            cost = calculate_cost(model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            _log_request(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "api_key": _mask_api_key(api_key),
                    "model": model,
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "cost": cost,
                    "latency_ms": int((time.monotonic() - start_time) * 1000),
                    "cache_hit": True,
                    "project_id": project_id,
                    "provider": provider,
                    "success": True,
                }
            )
            return JSONResponse(content=cached)

    # Call provider (with fallback)
    try:
        result, actual_provider = await _call_with_fallback(provider, model, messages, extra)
    except Exception as exc:
        _log_request(_build_error_record(api_key, model, project_id, provider, start_time, str(exc)))
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    # Calculate cost and log
    usage = result.get("usage", {})
    input_tokens: int = usage.get("prompt_tokens", 0)
    output_tokens: int = usage.get("completion_tokens", 0)
    cost = calculate_cost(model, input_tokens, output_tokens)
    latency_ms = int((time.monotonic() - start_time) * 1000)

    _log_request(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "api_key": _mask_api_key(api_key),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "latency_ms": latency_ms,
            "cache_hit": False,
            "project_id": project_id,
            "provider": actual_provider,
            "success": True,
        }
    )

    # Cache successful response
    if cache_key and cache_layer and cache_layer.is_available():
        cache_layer.set(cache_key, result)

    return JSONResponse(content=result)


@app.post("/v1/messages")
async def anthropic_messages(request: Request) -> JSONResponse:
    """
    Anthropic-compatible messages endpoint.

    Accepts requests in Anthropic format and returns responses in Anthropic format,
    routing through the proxy's provider selection logic.
    """
    start_time = time.monotonic()

    try:
        body: dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

    model: str = body.get("model", "claude-haiku-3")
    messages: list[dict[str, Any]] = list(body.get("messages", []))
    project_id: str = request.headers.get("X-Project-ID", "default")
    api_key = request.headers.get("x-api-key", "") or "anonymous"

    extra: dict[str, Any] = {}
    if "max_tokens" in body:
        extra["max_tokens"] = body["max_tokens"]
    if "temperature" in body:
        extra["temperature"] = body["temperature"]

    # Prepend system message if present
    if "system" in body:
        messages = [{"role": "system", "content": body["system"]}, *messages]

    estimated_tokens = _count_messages_tokens(messages)
    allowed, reason = _check_rate_limit(api_key, estimated_tokens)
    if not allowed:
        raise HTTPException(status_code=429, detail=reason)

    provider = router.route(model)

    try:
        if provider == "anthropic":
            cfg = router.get_client_config("anthropic")
            # Call Anthropic directly and return native format
            system_msg = ""
            non_system: list[dict[str, Any]] = []
            for msg in messages:
                if msg.get("role") == "system":
                    system_msg = str(msg.get("content", ""))
                else:
                    non_system.append(msg)

            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": extra.get("max_tokens", 4096),
                "messages": non_system,
            }
            if system_msg:
                payload["system"] = system_msg
            if "temperature" in extra:
                payload["temperature"] = extra["temperature"]

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{cfg['base_url']}/v1/messages",
                    json=payload,
                    headers={
                        "x-api-key": cfg["api_key"],
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                )
                resp.raise_for_status()
                result: dict[str, Any] = resp.json()

            in_tok = result.get("usage", {}).get("input_tokens", 0)
            out_tok = result.get("usage", {}).get("output_tokens", 0)
        else:
            # Route through internal OpenAI-format pipeline, then convert back
            openai_result, _ = await _call_with_fallback(provider, model, messages, extra)
            content_text = openai_result["choices"][0]["message"]["content"]
            oa_usage = openai_result.get("usage", {})
            in_tok = oa_usage.get("prompt_tokens", 0)
            out_tok = oa_usage.get("completion_tokens", 0)
            result = {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": content_text}],
                "model": model,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
            }
    except HTTPException:
        raise
    except Exception as exc:
        _log_request(_build_error_record(api_key, model, project_id, provider, start_time, str(exc)))
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    _log_request(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "api_key": _mask_api_key(api_key),
            "model": model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost": calculate_cost(model, in_tok, out_tok),
            "latency_ms": int((time.monotonic() - start_time) * 1000),
            "cache_hit": False,
            "project_id": project_id,
            "provider": provider,
            "success": True,
        }
    )
    return JSONResponse(content=result)


@app.get("/health")
async def health() -> JSONResponse:
    """Health check endpoint — returns Redis connectivity and basic counters."""
    redis_ok = cache_layer.is_available() if cache_layer else False
    cache_stats = cache_layer.get_stats() if cache_layer else {}
    return JSONResponse(
        content={
            "status": "healthy",
            "redis": "connected" if redis_ok else "unavailable",
            "cached_items": cache_stats.get("cached_items", 0),
            "requests_in_memory": len(request_log),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics() -> str:
    """Expose Prometheus text-format metrics."""
    lines: list[str] = []

    lines += [
        "# HELP llm_proxy_requests_total Total number of proxied requests",
        "# TYPE llm_proxy_requests_total counter",
    ]
    for key, count in metrics["requests"].items():
        parts = key.split("||")
        if len(parts) == 3:
            mdl, prov, ch = parts
            lines.append(
                f'llm_proxy_requests_total{{model="{mdl}",provider="{prov}",cache_hit="{ch}"}} {int(count)}'
            )

    lines += [
        "# HELP llm_proxy_tokens_total Total tokens processed",
        "# TYPE llm_proxy_tokens_total counter",
    ]
    for mdl, count in metrics["input_tokens"].items():
        lines.append(f'llm_proxy_tokens_total{{model="{mdl}",type="input"}} {int(count)}')
    for mdl, count in metrics["output_tokens"].items():
        lines.append(f'llm_proxy_tokens_total{{model="{mdl}",type="output"}} {int(count)}')

    lines += [
        "# HELP llm_proxy_cost_total Total cost in USD",
        "# TYPE llm_proxy_cost_total counter",
    ]
    for key, cost in metrics["cost"].items():
        parts = key.split("||")
        if len(parts) == 2:
            mdl, proj = parts
            lines.append(f'llm_proxy_cost_total{{model="{mdl}",project_id="{proj}"}} {cost:.8f}')

    lines += [
        "# HELP llm_proxy_latency_seconds Latency of the last request per model",
        "# TYPE llm_proxy_latency_seconds gauge",
    ]
    for mdl, latency in metrics["latency"].items():
        lines.append(f'llm_proxy_latency_seconds{{model="{mdl}"}} {latency:.4f}')

    return "\n".join(lines) + "\n"


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard() -> str:
    """HTML cost and usage dashboard with auto-refresh every 30 seconds."""
    today = datetime.now(timezone.utc).date().isoformat()

    total_requests = int(sum(metrics["requests"].values()))
    total_cost = sum(metrics["cost"].values())

    cost_by_project: dict[str, float] = defaultdict(float)
    for key, cost in metrics["cost"].items():
        parts = key.split("||")
        if len(parts) == 2:
            cost_by_project[parts[1]] += cost

    total_cached = sum(
        count for key, count in metrics["requests"].items() if key.endswith("||true")
    )
    cache_hit_rate = (total_cached / max(total_requests, 1)) * 100

    active_models = {key.split("||")[0] for key in metrics["requests"]}

    # Build table rows
    project_rows = "".join(
        f"<tr><td>{proj}</td><td>${cost:.6f}</td></tr>"
        for proj, cost in sorted(cost_by_project.items(), key=lambda x: -x[1])
    ) or '<tr><td colspan="2" class="empty">No cost data yet</td></tr>'

    recent_rows = ""
    for rec in list(reversed(list(request_log)))[:20]:
        status = "✅" if rec.get("success") else "❌"
        cache = " 💾" if rec.get("cache_hit") else ""
        ts = str(rec.get("timestamp", ""))[:19].replace("T", " ")
        recent_rows += (
            f"<tr>"
            f"<td>{ts}</td>"
            f"<td><code>{rec.get('model', '')}</code></td>"
            f"<td>{rec.get('provider', '')}</td>"
            f"<td>{rec.get('project_id', '')}</td>"
            f"<td>{rec.get('input_tokens', 0):,}</td>"
            f"<td>{rec.get('output_tokens', 0):,}</td>"
            f"<td>${rec.get('cost', 0):.6f}</td>"
            f"<td>{rec.get('latency_ms', 0)} ms</td>"
            f"<td>{status}{cache}</td>"
            f"</tr>"
        )
    if not recent_rows:
        recent_rows = '<tr><td colspan="9" class="empty">No requests yet</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="30">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LLM Token Proxy — Dashboard</title>
  <style>
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh}}
    .header{{background:#1e293b;padding:1.25rem 2rem;border-bottom:1px solid #334155;display:flex;align-items:center;gap:1rem}}
    .header h1{{font-size:1.25rem;color:#38bdf8;font-weight:700}}
    .header .sub{{color:#64748b;font-size:.8rem;margin-left:auto}}
    .container{{max-width:1280px;margin:0 auto;padding:1.5rem 2rem}}
    .stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.5rem}}
    .stat{{background:#1e293b;padding:1.25rem;border-radius:8px;border:1px solid #334155}}
    .stat .label{{font-size:.7rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em}}
    .stat .value{{font-size:1.8rem;font-weight:700;color:#38bdf8;margin-top:.25rem}}
    .card{{background:#1e293b;border-radius:8px;border:1px solid #334155;margin-bottom:1.25rem;overflow:hidden}}
    .card-header{{padding:.75rem 1.25rem;border-bottom:1px solid #334155;font-size:.75rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.06em}}
    table{{width:100%;border-collapse:collapse}}
    th,td{{padding:.6rem 1rem;text-align:left;font-size:.8rem;border-bottom:1px solid #1e293b}}
    th{{color:#64748b;font-weight:500;font-size:.7rem;text-transform:uppercase;background:#0f172a}}
    td{{color:#cbd5e1}}
    tr:last-child td{{border-bottom:none}}
    tr:hover td{{background:rgba(56,189,248,.04)}}
    code{{background:#0f172a;padding:.15em .4em;border-radius:4px;font-size:.8em;color:#7dd3fc}}
    .empty{{text-align:center;color:#475569;padding:2rem!important}}
    .footer{{text-align:center;color:#334155;font-size:.75rem;padding:1.5rem 0}}
    .footer a{{color:#475569;text-decoration:none}}
    @media(max-width:768px){{.stats{{grid-template-columns:repeat(2,1fr)}}}}
  </style>
</head>
<body>
<div class="header">
  <div>🔀</div>
  <h1>LLM Token Proxy</h1>
  <div class="sub">Auto-refreshes every 30 s &nbsp;·&nbsp; {today}</div>
</div>
<div class="container">
  <div class="stats">
    <div class="stat"><div class="label">Total Requests</div><div class="value">{total_requests:,}</div></div>
    <div class="stat"><div class="label">Total Cost</div><div class="value">${total_cost:.4f}</div></div>
    <div class="stat"><div class="label">Cache Hit Rate</div><div class="value">{cache_hit_rate:.1f}%</div></div>
    <div class="stat"><div class="label">Active Models</div><div class="value">{len(active_models)}</div></div>
  </div>
  <div class="card">
    <div class="card-header">Cost by Project</div>
    <table>
      <thead><tr><th>Project ID</th><th>Total Cost (USD)</th></tr></thead>
      <tbody>{project_rows}</tbody>
    </table>
  </div>
  <div class="card">
    <div class="card-header">Recent Requests (last 20)</div>
    <table>
      <thead>
        <tr>
          <th>Timestamp</th><th>Model</th><th>Provider</th><th>Project</th>
          <th>Input Tokens</th><th>Output Tokens</th><th>Cost</th><th>Latency</th><th>Status</th>
        </tr>
      </thead>
      <tbody>{recent_rows}</tbody>
    </table>
  </div>
</div>
<div class="footer">
  LLM Token Proxy &nbsp;·&nbsp;
  <a href="/metrics">Prometheus Metrics</a> &nbsp;·&nbsp;
  <a href="/health">Health Check</a> &nbsp;·&nbsp;
  <a href="/docs">API Docs</a>
</div>
</body>
</html>"""
