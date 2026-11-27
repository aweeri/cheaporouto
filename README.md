# CheapoRouto

**A cache-aware cheapest-provider gateway for OpenRouter.** Your own API key, your own model names, your own limits, and routing that prices every endpoint the way you are actually billed.

Most of this repo was LLM-generated.

```bash
docker compose up -d --build     # then open http://localhost:8787
```

![Dashboard](docs/dashboard.png)

## The problem it solves

OpenRouter's `provider.sort: "price"` ranks endpoints by their **uncached input price**. Agent traffic is not uncached: a typical Hermes/Claude-Code-style loop re-sends the same system prompt every turn, so 90-99% of input tokens are prompt-cache reads, billed at a completely different rate per provider. Sorting by list price picks the provider with the cheapest fresh tokens and, routinely, the most expensive cached ones.

CheapoRouto ranks by *effective* cost at your measured token mix:

```
eff = 1e6 * ((1 - cache_share) * prompt_price
             + cache_share   * cache_read_price
             + out_ratio     * completion_price)
```

`cache_share` and `out_ratio` are learned **per (provider, model) pair** from the `prompt_tokens_details.cached_tokens` (or `cache_read_input_tokens` / `prompt_cache_hit_tokens`) in real responses, using an exponentially-weighted moving average that adapts quickly for the first few samples and then settles. The first observation is blended into a pessimistic cold-start prior (30% cache) rather than treated as truth, and a pair is only trusted for routing after a few samples. The rates are persisted in SQLite across restarts. Streaming requests automatically get `stream_options.include_usage=true` so cached-token counts are reported. In the dashboard above, that is $0.0060/M effective instead of $0.0109/M for the same model on the provider "cheapest sort" picks.

**Provider stickiness** keeps a conversation on the provider that already has its prompt cache warm. Once a `(model, session)` is routed to a provider, it stays there unless another provider's effective all-in cost is lower by both a relative and an absolute margin (default >15% and >$0.001 per 1M tokens). Sessions are keyed by `X-Session-Id` / `X-Conversation-Id`, the request `user` field, or a hash of the first user message, so a new conversation starts fresh; idle stickiness expires after 30 minutes by default.

## Features

- **Own API keys** - clients use `sk-cr-...`, your OpenRouter key never leaves the container. Per-key request rate limits, daily USD budgets and per-key model patterns.
- **Custom model names** - `cheap` → `deepseek/deepseek-v4.1-flash-1017`, whatever you like. Unmapped ids pass through.
- **Whitelist / blacklist** - glob patterns (`deepseek/*`, `*:free`) enforced on every request, including passthrough ids.
- **Six routing algorithms** - `auto`, `cheapest`, `balanced`, `quality`, `fastest`, `fixed`, with a live preview table showing every endpoint's prices, quantisation, uptime and score.
- **Fallback order, not a hard pin** - the cheapest N providers are sent as an ordered list with `allow_fallbacks`, so a 429 or outage degrades instead of failing.
- **Web GUI** - setup, dashboard, routing, models, keys. No other config files, no restart to change routing.
- **Streaming + non-streaming**, `/v1/chat/completions`, `/v1/completions`, `/v1/models`, OpenAI-compatible.

## Routing modes

| mode | what it does | use for |
|---|---|---|
| `auto` | Re-weights cost against quality as the workload changes. Cache-heavy, short-output traffic gets pure cost ranking; uncached, output-heavy traffic gets an fp4 penalty, because there the price gap is noise and the quality drop is not. | default |
| `cheapest` | Effective cost only. | you only care about the bill |
| `balanced` | Cost weighted against uptime, latency and quantisation. | mixed human traffic |
| `quality` | Avoids fp4/mxfp4 rehosts unless nothing else is left. | real work you will read |
| `fastest` | Measured throughput first, cost as tiebreak. | interactive chat |
| `fixed` | Your explicit provider order, everything else as fallback. | you know your providers |

The `quality_weight` in `auto` is `clamp((0.85 - cache_share)/0.85) * clamp(out_ratio/0.05, 0.15, 1)`: it rises only when tokens are expensive *and* you are paying for a lot of generation.

## Prerequisites

- **Docker Engine** with **Docker Compose v2**. The bundled [`compose.yaml`](compose.yaml) uses `env_file.required`, which needs **Compose v2.24+**. On older versions, either upgrade or create `.env` yourself with `cp .env.example .env` and switch the `env_file` entry to `env_file: [.env]`.
- An **OpenRouter API key** (or any OpenAI-compatible upstream).

## Quick start (Docker Compose)

```bash
git clone https://github.com/cheaporouto/cheaporouto.git
cd cheaporouto

# Optional: create .env to set UPSTREAM_KEY and/or CHEAPOROUTO_PORT up front.
cp .env.example .env

docker compose up -d --build
docker exec cheaporouto cat /data/admin_token.txt   # admin token
```

Open `http://localhost:8787`, paste the admin token, add your upstream key in **Setup**, then create a client key in **API keys**. Point any OpenAI-compatible client at the gateway:

```bash
export OPENAI_BASE_URL=http://localhost:8787/v1
export OPENAI_API_KEY=sk-cr-...
curl "$OPENAI_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'content-type: application/json' \
  -d '{"model":"cheap","messages":[{"role":"user","content":"hi"}]}'
```

Follow logs with `docker compose logs -f`. Stop with `docker compose down`; your data persists in the named volume `cheaporouto-data`.

## Configuration

Runtime settings - routing mode, upstream URL, model aliases, whitelist/blacklist, keys, and the rest - live in the **SQLite database under `/data`** and are edited in the **web GUI**. They are not environment variables.

The app reads the following environment variables:

| var | default | meaning |
|---|---|---|
| `DATA_DIR` | `/data` | directory for the SQLite database and admin token |
| `UPSTREAM_KEY` | - | upstream (OpenRouter) key, alternative to the GUI |
| `OPENROUTER_API_KEY` | - | fallback alias for `UPSTREAM_KEY` (either works) |
| `MIN_SAMPLE_TOKENS` | `1000` | minimum input tokens before a response updates a pair's rate |
| `MIN_SAMPLES_FOR_ROUTING` | `3` | samples before a pair's learned rate is trusted for routing |
| `COLD_START_CACHE_SHARE` | `0.3` | pessimistic cache-hit prior for untried pairs |
| `COLD_START_OUT_RATIO` | `0.005` | output/input prior for untried pairs |
| `VENDOR_CACHE_PRIOR` | `0.9` | cache-hit prior for the model vendor's own endpoint, so it is not hidden by a pessimistic cold start |
| `EXPLORE_PCT` | `0.05` | fraction of new conversations spent probing an unsampled provider, so the true cheapest is discovered (`0` disables) |
| `STICKY_MARGIN_PCT` | `0.15` | relative saving required to abandon a warm provider |
| `STICKY_MARGIN_ABS_USD_M` | `0.001` | absolute saving per 1M tokens required to abandon a warm provider |
| `STICKY_TTL_SECONDS` | `1800` | idle time after which a conversation's stickiness expires |

> **`CHEAPOROUTO_PORT`** is a **Docker Compose-only** variable (default `8787`). It sets the host port mapped to the container's port `8000` and is **not** read by the app.

> **`UPSTREAM_URL` is not an environment variable.** It is a database/GUI setting (default `https://openrouter.ai/api/v1`) that you edit in the dashboard **Setup** tab. Any OpenAI-compatible upstream works.

## Usage / API

| path | auth | purpose |
|---|---|---|
| `POST /v1/chat/completions` | client key | main endpoint, streaming and non-streaming |
| `POST /v1/completions` | client key | legacy completions |
| `GET /v1/models` | client key | your aliases |
| `GET /healthz` | none | liveness |

Admin (Bearer admin token): `/admin/api/state`, `/setup`, `/settings`, `/keys`, `/ranking?model=`, `/upstream-models?q=`, `/usage`, `/test-upstream`, `/export`.

OpenAPI docs are served at `/api/docs`; the dashboard is at `/`.

Per-request opt-out: send `X-CheapoRouto: off`, or include your own `provider` object in the request body (yours always wins).

## Development (local run)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

DATA_DIR=./data uvicorn cheaporouto.main:app --reload --port 8000
```

A local run writes its SQLite database and admin token to `./data` (or whatever `DATA_DIR` points at).

## Data, backup & updates

All state lives in the named volume `cheaporouto-data`, mounted at `/data` inside the container: `cheaporouto.db` (SQLite) and `admin_token.txt`.

Back up the volume:

```bash
docker run --rm -v cheaporouto-data:/data -v "$PWD":/backup alpine \
  tar czf /backup/cheaporouto-backup.tgz -C /data .
```

Update to the latest code:

```bash
git pull && docker compose up -d --build
```

Reset everything (this **destroys** the database and admin token):

```bash
docker compose down -v
```

## Project structure

```
cheaporouto/
├── cheaporouto/
│   ├── main.py            # FastAPI app: client API, admin API, routing glue
│   ├── routing.py         # endpoint ranking, effective-cost math, routing modes
│   ├── store.py           # SQLite persistence: settings, keys, usage, learned rates
│   └── static/
│       └── index.html     # single-page dashboard / GUI
├── docs/
│   └── dashboard.png      # screenshot used in this README
├── .github/
│   └── workflows/
│       └── docker.yml     # CI: build the container image
├── Dockerfile             # multi-stage build, non-root uid 10001
├── compose.yaml           # Compose service, named volume, healthcheck
├── requirements.txt       # fastapi, uvicorn, httpx
├── .env.example           # documented environment variables
└── README.md
```

## Security notes

- The container runs as uid 10001 and only writes to `/data`.
- Admin and client keys are stored in the SQLite database under `/data`; the admin token file is written with mode 600. The GUI never returns full keys except once at creation.
- Nothing is exposed to the internet by the image itself. If you bind it publicly, put it behind TLS and treat client keys as bearer credentials.
- `docs/dashboard.png` contains generated demo data, not a real account.

## Troubleshooting

- **Port already in use** - change the host port with `CHEAPOROUTO_PORT` (e.g. `CHEAPOROUTO_PORT=9000` in `.env`), then `docker compose up -d`.
- **`no upstream key yet` in the logs** - set `UPSTREAM_KEY` (or `OPENROUTER_API_KEY`) in the environment, or add the key in the dashboard **Setup** tab.
- **Permission errors on a host bind mount** - if you replaced the named volume with `./data:/data`, run `sudo chown -R 10001:10001 ./data`.

## License

MIT
