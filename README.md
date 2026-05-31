# llm-token-proxy

A production-ready, cost-aware caching proxy for LLM APIs. Drop it in front of OpenAI, Anthropic, or Ollama to get automatic response caching, per-key rate limiting, per-project cost tracking, Prometheus metrics, and a live HTML dashboard — all through a single OpenAI-compatible API surface.

---

## Architecture

```
                         ┌─────────────────────────────────────────────────────┐
                         │                  LLM Token Proxy                     │
                         │                  (FastAPI · port 8080)               │
                         │                                                       │
  Client (curl / SDK) ──►│  1. Rate Limiting   2. Cache Check   3. Route Model  │
  POST /v1/chat/         │     60 req/min          Redis               ↓        │
  completions            │    100k tok/hr      ┌───────┐      ┌─────────────┐   │
  (OpenAI format)        │         │           │  HIT  │      │  Providers  │   │
                         │         ▼           │  ───  │      │  ─────────  │   │
                         │    [allowed?] ──No──► 429   │      │  OpenAI     │   │
                         │         │     Yes   └───────┘  ┌──►│  Anthropic  │   │
                         │         ▼                       │  │  Ollama     │   │
                         │    Cache Key (SHA-256)          │  └──────┬──────┘   │
                         │    Cache Lookup ────────────────┘         │          │
                         │    (Miss) ──────────────────────────────► │          │
                         │                                            ▼          │
                         │    Token Count · Cost · Log ◄─── Response            │
                         │    Cache Store · Return ──────────────────────────►  │
                         └─────────────────────────────────────────────────────┘
                                        │                  │
                               requests.jsonl         Redis cache
                               /metrics (Prometheus)
                               /dashboard (HTML)
```

---

## Features

- **OpenAI-compatible API** — drop-in replacement; works with any OpenAI SDK
- **Anthropic-compatible endpoint** — `/v1/messages` for native Anthropic clients
- **Smart provider routing** — `claude-*` → Anthropic, `gpt-*` → OpenAI, everything else → Ollama
- **Automatic fallback** — if a provider fails, routes to the configured fallback
- **Redis response cache** — SHA-256 keyed on normalised prompt + model + params; configurable TTL
- **Per-key rate limiting** — 60 requests/minute and 100k tokens/hour per API key (in-memory)
- **Cost tracking** — per-request USD cost based on published pricing, grouped by project
- **Prometheus metrics** — `requests_total`, `tokens_total`, `cost_total`, `latency_seconds`
- **HTML dashboard** — live cost breakdown, recent request table, auto-refreshes every 30 s
- **Request logging** — JSONL file + in-memory ring buffer (last 1000 requests)

---

## Quick Start

### With Docker Compose (recommended)

```bash
git clone https://github.com/yourusername/llm-token-proxy
cd llm-token-proxy

# Copy and edit the config
cp config.yaml.example config.yaml

# Set your API keys
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...

# Start proxy + Redis
docker compose up -d

# Verify
curl http://localhost:8080/health
```

### Without Docker

```bash
# Start Redis (required for caching)
docker run -d -p 6379:6379 redis:7-alpine

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp config.yaml.example config.yaml
export OPENAI_API_KEY=sk-...

uvicorn proxy:app --host 0.0.0.0 --port 8080 --reload
```

---

## Configuration

Edit `config.yaml` (copied from `config.yaml.example`):

```yaml
server:
  host: "0.0.0.0"
  port: 8080

redis:
  url: "redis://localhost:6379"
  ttl_seconds: 3600       # Cache TTL (1 hour default)
  enabled: true

providers:
  openai:
    api_key: "${OPENAI_API_KEY}"   # Expanded from env at startup
    base_url: "https://api.openai.com/v1"
    fallback: "ollama"             # Route here if OpenAI fails
  anthropic:
    api_key: "${ANTHROPIC_API_KEY}"
    base_url: "https://api.anthropic.com"
    fallback: "ollama"
  ollama:
    base_url: "http://localhost:11434"

rate_limiting:
  requests_per_minute: 60
  tokens_per_hour: 100000
```

`${ENV_VAR}` placeholders in the config file are expanded from environment variables at startup.

---

## API Usage

### OpenAI-compatible chat completions

Works with the official OpenAI Python SDK — just change `base_url`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="any-key")
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Explain Kubernetes in one sentence."}],
)
print(response.choices[0].message.content)
```

Or with curl:

```bash
# OpenAI model
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -H "X-Project-ID: my-project" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hello!"}]}'

# Anthropic model (same endpoint)
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $ANTHROPIC_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-haiku-3", "messages": [{"role": "user", "content": "Hello!"}]}'

# Local Ollama model (free)
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3.2", "messages": [{"role": "user", "content": "Hello!"}]}'
```

### Anthropic-native endpoint

```bash
curl -s http://localhost:8080/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-haiku-3",
    "max_tokens": 256,
    "system": "You are a helpful assistant.",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

### Project-based cost tracking

Pass `X-Project-ID` to group costs by team or application:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "X-Project-ID: team-platform" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]}'
```

---

## Dashboard

Open [http://localhost:8080/dashboard](http://localhost:8080/dashboard) in your browser:

```
┌─────────────────────────────────────────────────────────────────┐
│  🔀 LLM Token Proxy          Auto-refreshes every 30s · today   │
├──────────────┬──────────────┬──────────────┬────────────────────┤
│ Total Reqs   │  Total Cost  │ Cache Hit %  │  Active Models     │
│   1,247      │   $0.3841    │   43.2%      │       4            │
├──────────────┴──────────────┴──────────────┴────────────────────┤
│ Cost by Project                                                  │
│  team-platform    $0.2134                                        │
│  team-search      $0.1184                                        │
│  default          $0.0523                                        │
├──────────────────────────────────────────────────────────────────┤
│ Recent Requests (last 20)                                        │
│  Time        Model          Provider   Project   In   Out  Cost  │
│  14:32:01    gpt-4o-mini    openai     platform  45   312  $0.00 │
│  14:31:58    claude-haiku-3 anthropic  search    89   204  $0.00 │
│  14:31:44    llama3.2       ollama     default    12    88  $0.00 │
└──────────────────────────────────────────────────────────────────┘
```

---

## Prometheus Metrics

```bash
curl http://localhost:8080/metrics
```

```
llm_proxy_requests_total{model="gpt-4o-mini",provider="openai",cache_hit="false"} 843
llm_proxy_requests_total{model="gpt-4o-mini",provider="openai",cache_hit="true"} 404
llm_proxy_tokens_total{model="gpt-4o-mini",type="input"} 184320
llm_proxy_tokens_total{model="gpt-4o-mini",type="output"} 423810
llm_proxy_cost_total{model="gpt-4o-mini",project_id="team-platform"} 0.21340000
llm_proxy_latency_seconds{model="gpt-4o-mini"} 0.4832
```

Scrape with Prometheus and visualise in Grafana for production monitoring.

---

## Cost Tracking

The proxy calculates per-request USD cost using the pricing table in `pricing.py`:

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|---|---|---|
| claude-opus-4-5 | $15.00 | $75.00 |
| claude-sonnet-4-5 | $3.00 | $15.00 |
| claude-haiku-3 | $0.25 | $1.25 |
| gpt-4o | $2.50 | $10.00 |
| gpt-4o-mini | $0.15 | $0.60 |
| llama3.2 / Ollama | $0.00 | $0.00 |

Costs are aggregated per `X-Project-ID` header value, logged to `requests.jsonl`, and exposed via `/metrics` and `/dashboard`.

---

## Rate Limiting

Rate limits are enforced in-memory per API key (from the `Authorization: Bearer` header):

| Limit | Window | Behaviour on breach |
|---|---|---|
| 60 requests | Sliding 60-second window | HTTP 429 |
| 100,000 tokens | Rolling 1-hour window | HTTP 429 |

Limits are configurable in `config.yaml` under `rate_limiting`.

---

## Project Structure

```
llm-token-proxy/
├── proxy.py              # FastAPI application (main entrypoint)
├── pricing.py            # LLM pricing table and cost calculation
├── cache.py              # Redis caching layer
├── requirements.txt
├── config.yaml.example   # Configuration template
├── Dockerfile
├── docker-compose.yml    # proxy + redis services
└── .github/
    └── workflows/
        └── ci.yml        # Syntax checks, import tests, unit tests
```
