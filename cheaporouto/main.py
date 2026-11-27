"""CheapoRouto - cache-aware OpenAI-compatible gateway for OpenRouter."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import logging
import os
import random
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import routing, store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cheaporouto")

STATIC_DIR = Path(__file__).parent / "static"
VERSION = "1.0.0"
MIN_SAMPLE_TOKENS = int(os.environ.get("MIN_SAMPLE_TOKENS", "1000"))
MIN_SAMPLES_FOR_ROUTING = int(os.environ.get("MIN_SAMPLES_FOR_ROUTING", "3"))

# Pessimistic prior for a (provider, model) pair with no history. Assuming a
# high cache-hit rate would make an untried provider look cheap on hope.
COLD_START_CACHE_SHARE = float(os.environ.get("COLD_START_CACHE_SHARE", "0.3"))
COLD_START_OUT_RATIO = float(os.environ.get("COLD_START_OUT_RATIO", "0.005"))

# The model's own vendor endpoint is the one that reliably serves prompt cache
# hits (DeepSeek reports ~96% where rehosts sit far lower), so it starts with an
# optimistic prior instead of the pessimistic rehost one. Without this it looks
# expensive at list price, never gets sampled, and the real winner stays invisible.
VENDOR_CACHE_PRIOR = float(os.environ.get("VENDOR_CACHE_PRIOR", "0.9"))

# Fraction of NEW conversations (no sticky provider yet) that are spent probing a
# starved (provider, model) pair, so every candidate accumulates real evidence
# instead of the first winner locking the others out forever.
EXPLORE_PCT = float(os.environ.get("EXPLORE_PCT", "0.05"))

# Per-(provider, model) EWMA learning. Fast adaptation for the first few
# samples, then a slow steady-state rate so a single cold probe cannot swing it.
EWMA_ALPHA_WARM = 0.15
EWMA_ALPHA_STEADY = 0.04
EWMA_WARM_SAMPLES = 15

# Provider stickiness (warm prompt caches). A sticky provider is only abandoned
# when an alternative is cheaper by BOTH a relative and an absolute margin.
# The absolute margin is USD per 1M tokens, matching effective_usd_m.
STICKY_MARGIN_PCT = float(os.environ.get("STICKY_MARGIN_PCT", "0.15"))
STICKY_MARGIN_ABS_USD_M = float(os.environ.get("STICKY_MARGIN_ABS_USD_M", "0.001"))
STICKY_TTL_SECONDS = int(os.environ.get("STICKY_TTL_SECONDS", "1800"))

store.init()

app = FastAPI(title="CheapoRouto", version=VERSION, docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_hits: dict[int, deque] = defaultdict(deque)


# --------------------------------------------------------------------------- helpers

def mask(token: str) -> str:
    return ("***" + token[-4:]) if token else ""


def bearer(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def require_admin(request: Request) -> None:
    token = bearer(request)
    admin = store.get("admin_token") or ""
    if not token or not admin or token != admin:
        raise HTTPException(status_code=401, detail="admin token required")


def upstream(path: str) -> str:
    base = (store.get("upstream_url") or "https://openrouter.ai/api/v1").rstrip("/")
    return "%s/%s" % (base, path.lstrip("/"))


def upstream_headers() -> dict[str, str]:
    return {
        "Authorization": "Bearer " + (store.get("upstream_key") or ""),
        "Content-Type": "application/json",
        "HTTP-Referer": store.get("referer") or "https://github.com/cheaporouto",
        "X-Title": store.get("title") or "CheapoRouto",
    }


def model_allowed(model: str, extra: list[str] | None = None) -> bool:
    patterns = extra if extra else (store.get("whitelist") or [])
    blocked = store.get("blacklist") or []
    if any(fnmatch.fnmatch(model, pat) for pat in blocked):
        return False
    if patterns and not any(fnmatch.fnmatch(model, pat) for pat in patterns):
        return False
    return True


def resolve_model(name: str) -> tuple[str, str]:
    aliases = store.get("aliases") or {}
    if name in aliases:
        return name, aliases[name]
    return name, name


def pace(key: dict[str, Any]) -> None:
    """Per-key RPM and daily budget enforcement."""
    key_id = int(key["id"])
    if key.get("rpm"):
        window = _hits[key_id]
        now = time.time()
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= int(key["rpm"]):
            raise HTTPException(status_code=429, detail="rate limit exceeded for this key")
        window.append(now)
    budget = float(key.get("daily_usd") or 0)
    if budget > 0 and store.spend_today(key_id) >= budget:
        raise HTTPException(status_code=429, detail="daily budget exhausted for this key")


def parse_usage(usage: dict[str, Any]) -> tuple[int, int, int]:
    """Return (uncached_prompt, cached, completion) from an upstream usage block.

    OpenRouter reports ``prompt_tokens`` plus ``prompt_tokens_details.cached_tokens``;
    Anthropic-style upstreams use ``cache_read_input_tokens`` and DeepSeek uses
    ``prompt_cache_hit_tokens``. The existing convention treats prompt_tokens as
    the uncached portion and cached tokens as a separate count.
    """
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(
        details.get("cached_tokens")
        or usage.get("cache_read_input_tokens")
        or usage.get("prompt_cache_hit_tokens")
        or 0
    )
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return prompt, cached, completion


def learn(usage: dict[str, Any], provider: str | None, model: str) -> None:
    """Update the per-(provider, model) EWMA cache-hit and output ratios.

    The first observation is blended into the pessimistic cold-start prior
    rather than treated as truth, so one small cold request cannot pin a pair
    at 0% cache.
    """
    prompt, cached, completion = parse_usage(usage)
    total_in = prompt + cached
    if total_in < MIN_SAMPLE_TOKENS or not provider:
        return
    observed_cache = cached / total_in
    observed_out = completion / total_in
    rate = store.get_cache_rate(provider, model)
    if rate:
        samples = int(rate["samples"] or 0)
        cache_share = float(rate["cache_share"])
        out_ratio = float(rate["out_ratio"])
    else:
        samples = 0
        cache_share = prior_cache_share(provider, model)
        out_ratio = COLD_START_OUT_RATIO
    alpha = EWMA_ALPHA_WARM if samples < EWMA_WARM_SAMPLES else EWMA_ALPHA_STEADY
    cache_share = (1 - alpha) * cache_share + alpha * observed_cache
    out_ratio = (1 - alpha) * out_ratio + alpha * observed_out
    samples += 1
    store.put_cache_rate(provider, model, round(cache_share, 6), round(out_ratio, 6), samples)
    # Keep the global aggregate for the dashboard; routing uses per-pair rates.
    global_samples = int(store.get("learn_samples") or 0)
    g_alpha = EWMA_ALPHA_WARM if global_samples < EWMA_WARM_SAMPLES else EWMA_ALPHA_STEADY
    store.put("cache_share", round((1 - g_alpha) * float(store.get("cache_share") or COLD_START_CACHE_SHARE)
                                   + g_alpha * observed_cache, 6))
    store.put("out_ratio", round((1 - g_alpha) * float(store.get("out_ratio") or COLD_START_OUT_RATIO)
                                 + g_alpha * observed_out, 6))
    store.put("learn_samples", global_samples + 1)


def prior_cache_share(slug: str, model: str) -> float:
    """Cold-start cache-hit prior for a (provider, model) pair."""
    vendor = (model.split("/")[0] if "/" in model else "").strip().lower()
    return VENDOR_CACHE_PRIOR if slug and slug == vendor else COLD_START_CACHE_SHARE


def session_key(request: Request, body: dict[str, Any]) -> str | None:
    """Stable conversation id so a new conversation starts without stickiness."""
    for header in ("x-session-id", "x-conversation-id"):
        value = request.headers.get(header)
        if value:
            return value.strip()
    user = body.get("user")
    if user:
        return "user:" + str(user)
    for message in body.get("messages") or []:
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, (list, dict)):
                content = json.dumps(content, sort_keys=True)
            return "conv:" + hashlib.sha1(str(content).encode("utf-8")).hexdigest()[:16]
    return None


def explore(ranked: list[dict[str, Any]], model: str, session: str | None) -> list[dict[str, Any]]:
    """Spend a small slice of new conversations probing a never-sampled provider.

    Sticky sessions and a pure cost sort both starve every pair that does not win
    immediately, so the true cheapest can stay invisible forever. One probed
    provider per new conversation keeps the evidence flowing and the cache warm
    for the whole turn.
    """
    if not ranked or not session or EXPLORE_PCT <= 0 or store.get_sticky(model, session):
        return ranked
    if random.random() >= EXPLORE_PCT:
        return ranked
    starved = [row for row in ranked[1:] if int(row.get("samples") or 0) < MIN_SAMPLES_FOR_ROUTING]
    if not starved:
        return ranked
    # Probe the pair with the best *possible* cost (all-cached), not the cheapest
    # cold price: the upside is what we are trying to discover.
    probe = min(starved, key=lambda row: 0.05 * row["prompt_usd_m"] + 0.95 * row["cache_usd_m"]
                + 0.005 * row["completion_usd_m"])
    log.info("exploring %s for %s (%d samples)", probe["slug"], model, int(probe.get("samples") or 0))
    return [probe] + [row for row in ranked if row["slug"] != probe["slug"]]


def apply_stickiness(ranked: list[dict[str, Any]], model: str,
                     session: str | None) -> list[dict[str, Any]]:
    """Keep a warm provider first unless an alternative is materially cheaper."""
    if not session or not ranked:
        return ranked
    sticky = store.get_sticky(model, session)
    if not sticky:
        return ranked
    if time.time() - float(sticky["updated_at"]) > STICKY_TTL_SECONDS:
        store.delete_sticky(model, session)
        return ranked
    provider = sticky["provider"]
    sticky_row = next((row for row in ranked if row["slug"] == provider), None)
    if sticky_row is None:
        return ranked
    if ranked[0]["slug"] == provider:
        return ranked
    alternatives = [row for row in ranked if row["slug"] != provider]
    if not alternatives:
        return ranked
    best = min(alternatives, key=lambda row: row["effective_usd_m"])
    sticky_cost = float(sticky_row["effective_usd_m"])
    best_cost = float(best["effective_usd_m"])
    if sticky_cost <= 0:
        return ranked
    cheaper_pct = (sticky_cost - best_cost) / sticky_cost
    cheaper_abs_usd_m = sticky_cost - best_cost
    if cheaper_pct > STICKY_MARGIN_PCT and cheaper_abs_usd_m > STICKY_MARGIN_ABS_USD_M:
        return ranked
    return [sticky_row] + alternatives


async def pick(model: str, mode: str | None = None,
               session: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    client: httpx.AsyncClient = app.state.client
    global_cache = float(store.get("cache_share") or COLD_START_CACHE_SHARE)
    global_out = float(store.get("out_ratio") or COLD_START_OUT_RATIO)
    learned = store.cache_rates_for_model(model)
    endpoints = await routing.fetch_endpoints(
        client, store.get("upstream_url"), store.get("upstream_key") or "",
        model, int(store.get("price_ttl") or 600))
    rows: list[dict[str, Any]] = []
    for endpoint in endpoints:
        slug = routing.slug_of(endpoint)
        rate = learned.get(slug)
        samples = int(rate["samples"]) if rate else 0
        # Only trust a pair once it has enough observations; otherwise price it
        # with the pessimistic cold-start prior instead of a noisy early rate.
        if rate and samples >= MIN_SAMPLES_FOR_ROUTING:
            cache_share = float(rate["cache_share"])
            out_ratio = float(rate["out_ratio"])
            trusted = True
        else:
            cache_share = prior_cache_share(slug, model)
            out_ratio = COLD_START_OUT_RATIO
            trusted = False
        row = routing.normalize(endpoint, cache_share, out_ratio)
        if row:
            row["learned"] = trusted
            row["samples"] = samples
            rows.append(row)
    ranked = routing.rank(
        rows, mode or store.get("routing_mode") or "auto",
        cache_share=global_cache, out_ratio=global_out,
        allow_fp4=bool(store.get("allow_fp4")),
        min_uptime=float(store.get("min_uptime") or 95),
        fixed_order=store.get("fixed_order") or [])
    ranked = explore(ranked, model, session)
    ranked = apply_stickiness(ranked, model, session)
    ctx = {"cache_share": global_cache, "out_ratio": global_out,
           "quality_weight": routing.auto_quality_weight(global_cache, global_out),
           "learned_pairs": len(learned),
           "sticky": bool(session and store.get_sticky(model, session))}
    return ranked, ctx


def alternative_cost(ranked: list[dict[str, Any]]) -> float:
    """What OpenRouter's own price sort would have paid (it ranks uncached input)."""
    if not ranked:
        return 0.0
    return min(ranked, key=lambda r: (r["prompt_usd_m"], r["completion_usd_m"]))["effective_usd_m"]


# --------------------------------------------------------------------------- lifecycle

@app.on_event("startup")
async def _startup() -> None:
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=900.0, write=60.0, pool=15.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50))
    env_key = (os.environ.get("UPSTREAM_KEY") or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if env_key and not store.get("upstream_key"):
        store.put("upstream_key", env_key)
        log.info("upstream key loaded from environment")
    if not store.get("upstream_key"):
        log.warning("no upstream key yet - open the GUI and finish setup")


@app.on_event("shutdown")
async def _shutdown() -> None:
    await app.state.client.aclose()


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return {"ok": True, "version": VERSION, "configured": bool(store.get("upstream_key")),
            "routing_mode": store.get("routing_mode"), "cache_share": store.get("cache_share")}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# --------------------------------------------------------------------------- client API

@app.get("/v1/models")
async def models(request: Request) -> dict[str, Any]:
    key = store.find_key(bearer(request))
    if not key or not key["enabled"]:
        raise HTTPException(status_code=401, detail="invalid api key")
    aliases = store.get("aliases") or {}
    data = []
    for alias, real in aliases.items():
        if not model_allowed(real, key["models"]):
            continue
        data.append({"id": alias, "object": "model", "owned_by": "cheaporouto", "root": real})
    if not data:
        data = [{"id": real, "object": "model", "owned_by": "cheaporouto"}
                for real in sorted({v for v in aliases.values() if model_allowed(v, key["models"])})]
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    key = store.find_key(bearer(request))
    if not key or not key["enabled"]:
        raise HTTPException(status_code=401, detail="invalid api key")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="body must be JSON")

    alias, model = resolve_model(str(body.get("model") or ""))
    if not model:
        raise HTTPException(status_code=400, detail="model is required")
    if not model_allowed(model, key["models"]):
        raise HTTPException(status_code=403, detail="model not permitted for this key")
    if not store.get("upstream_key"):
        raise HTTPException(status_code=503, detail="upstream key not configured")
    pace(key)

    body["model"] = model
    if body.get("stream"):
        # OpenRouter only emits usage on a stream when asked; without this the
        # per-pair learner never sees cached-token counts from streaming clients.
        stream_options = body.get("stream_options")
        if not isinstance(stream_options, dict):
            stream_options = {}
        stream_options.setdefault("include_usage", True)
        body["stream_options"] = stream_options
    session = session_key(request, body)
    ranked, ctx = await pick(model, session=session)
    mode = store.get("routing_mode") or "auto"
    if routing.MODES and mode not in routing.MODES:
        mode = "auto"
    order = [r["slug"] for r in ranked[: int(store.get("top_n") or 3)]]
    if order and "provider" not in body and request.headers.get("x-cheaporouto", "").lower() not in {"off", "0"}:
        body["provider"] = {"order": order, "allow_fallbacks": True}

    alt = alternative_cost(ranked)
    started = time.time()
    headers = upstream_headers()

    if body.get("stream"):
        async def gen():
            provider = None
            usage: dict[str, Any] = {}
            try:
                async with app.state.client.stream("POST", upstream("chat/completions"), json=body, headers=headers) as resp:
                    if resp.status_code >= 400:
                        raw = await resp.aread()
                        yield b"data: " + json.dumps({"error": {
                            "message": raw.decode("utf-8", "replace")[:2000], "code": resp.status_code}}).encode() + b"\n\n"
                        return
                    async for line in resp.aiter_lines():
                        if line.startswith("data: ") and line[6:].strip() not in ("", "[DONE]"):
                            try:
                                chunk = json.loads(line[6:])
                            except json.JSONDecodeError:
                                chunk = None
                            if chunk:
                                provider = chunk.get("provider") or provider
                                if chunk.get("usage"):
                                    usage = chunk["usage"]
                        yield (line + "\n\n").encode()
            except Exception as exc:  # client-side disconnect safety
                log.warning("stream failed: %s", exc)
                yield b"data: " + json.dumps({"error": {"message": str(exc)}}).encode() + b"\n\n"
                return
            _finish(key, alias, model, provider, mode, usage, alt, started, session)
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    resp = await app.state.client.post(upstream("chat/completions"), json=body, headers=headers)
    if resp.status_code >= 400:
        try:
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        except Exception:
            return JSONResponse(status_code=resp.status_code,
                                content={"error": {"message": resp.text[:2000], "code": resp.status_code}})
    payload = resp.json()
    _finish(key, alias, model, payload.get("provider"), mode, payload.get("usage") or {},
            alt, started, session)
    return JSONResponse(content=payload)


def _finish(key: dict[str, Any], alias: str, model: str, provider: str | None, mode: str,
            usage: dict[str, Any], alt: float, started: float,
            session: str | None = None) -> None:
    prompt, cached, completion = parse_usage(usage)
    cost = float(usage.get("cost") or 0.0)
    store.record_request(key_id=key["id"], alias=alias, model=model, provider=provider, mode=mode,
                         in_tokens=prompt + cached, cached_tokens=cached, out_tokens=completion,
                         cost=cost, alt_cost=alt * (prompt + cached) / 1e6, ms=int((time.time() - started) * 1000))
    if usage:
        learn(usage, provider, model)
    if provider and session:
        store.put_sticky(model, session, provider)
    log.info("key=%s model=%s provider=%s tokens=%s/%s cached=%s cost=%.6f mode=%s",
             key["name"], model, provider, prompt, completion, cached, cost, mode)


@app.post("/v1/completions")
async def completions(request: Request):
    key = store.find_key(bearer(request))
    if not key or not key["enabled"]:
        raise HTTPException(status_code=401, detail="invalid api key")
    body = await request.json()
    _, model = resolve_model(str(body.get("model") or ""))
    if not model_allowed(model, key["models"]):
        raise HTTPException(status_code=403, detail="model not permitted for this key")
    pace(key)
    body["model"] = model
    resp = await app.state.client.post(upstream("completions"), json=body, headers=upstream_headers())
    return JSONResponse(status_code=resp.status_code,
                        content=resp.json() if resp.status_code < 400 else {"error": resp.text[:2000]})


# --------------------------------------------------------------------------- admin API

@app.get("/admin/api/state")
async def admin_state(request: Request) -> dict[str, Any]:
    require_admin(request)
    settings = store.settings_snapshot(mask_secrets=True)
    keys = [{**k, "key": mask(k["key"])} for k in store.list_keys()]
    return {"version": VERSION, "settings": settings, "keys": keys, "stats": store.stats(),
            "modes": list(routing.MODES), "cache_rates": store.cache_rates(100),
            "stickiness": {"margin_pct": STICKY_MARGIN_PCT,
                           "margin_abs_usd_m": STICKY_MARGIN_ABS_USD_M,
                           "ttl_seconds": STICKY_TTL_SECONDS}}


@app.post("/admin/api/setup")
async def admin_setup(request: Request) -> dict[str, Any]:
    require_admin(request)
    payload = await request.json()
    upstream_key = (payload.get("upstream_key") or "").strip()
    if upstream_key:
        store.put("upstream_key", upstream_key)
    for field in ("upstream_url", "referer", "title"):
        if payload.get(field):
            store.put(field, str(payload[field]).strip())
    return {"ok": True, "configured": bool(store.get("upstream_key"))}


@app.post("/admin/api/test-upstream")
async def admin_test(request: Request) -> dict[str, Any]:
    require_admin(request)
    try:
        resp = await app.state.client.get(
            "%s/models" % (store.get("upstream_url") or "").rstrip("/"),
            headers={"Authorization": "Bearer " + (store.get("upstream_key") or "")}, timeout=20)
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return {"ok": True, "models": len(data)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:300]}


@app.post("/admin/api/settings")
async def admin_settings(request: Request) -> dict[str, Any]:
    require_admin(request)
    payload = await request.json()
    editable = {
        "routing_mode": str, "top_n": int, "allow_fp4": bool, "min_uptime": float,
        "price_ttl": int, "whitelist": list, "blacklist": list, "aliases": dict,
        "fixed_order": list, "upstream_url": str, "title": str, "referer": str,
    }
    changed = {}
    for field, caster in editable.items():
        if field not in payload:
            continue
        try:
            value = caster(payload[field])
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="bad value for %s" % field)
        if field == "routing_mode" and value not in routing.MODES:
            raise HTTPException(status_code=400, detail="unknown routing mode")
        store.put(field, value)
        changed[field] = value
    if "upstream_key" in payload and payload["upstream_key"]:
        store.put("upstream_key", str(payload["upstream_key"]).strip())
        changed["upstream_key"] = "updated"
    if "admin_token" in payload and payload["admin_token"]:
        store.put("admin_token", str(payload["admin_token"]).strip())
        changed["admin_token"] = "updated"
    routing.clear_cache()
    return {"ok": True, "changed": list(changed)}


@app.get("/admin/api/ranking")
async def admin_ranking(request: Request, model: str, mode: str | None = None) -> dict[str, Any]:
    require_admin(request)
    ranked, ctx = await pick(model, mode)
    return {"model": model, "mode": mode or store.get("routing_mode"), "context": ctx,
            "rows": ranked[:15], "order": [r["slug"] for r in ranked[: int(store.get("top_n") or 3)]]}


@app.get("/admin/api/upstream-models")
async def admin_upstream_models(request: Request, q: str = "") -> dict[str, Any]:
    require_admin(request)
    try:
        resp = await app.state.client.get(
            "%s/models" % (store.get("upstream_url") or "").rstrip("/"),
            headers={"Authorization": "Bearer " + (store.get("upstream_key") or "")}, timeout=25)
        resp.raise_for_status()
        rows = resp.json().get("data") or []
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:300], "data": []}
    needle = q.lower().strip()
    out = [{"id": m["id"], "name": m.get("name") or m["id"],
            "prompt": float((m.get("pricing") or {}).get("prompt") or 0) * 1e6,
            "completion": float((m.get("pricing") or {}).get("completion") or 0) * 1e6} for m in rows]
    if needle:
        out = [m for m in out if needle in m["id"].lower() or needle in m["name"].lower()]
    out.sort(key=lambda m: m["id"])
    return {"ok": True, "data": out[:200]}


@app.post("/admin/api/keys")
async def admin_create_key(request: Request) -> dict[str, Any]:
    require_admin(request)
    payload = await request.json()
    key = store.create_key(
        name=(payload.get("name") or "key").strip(),
        rpm=int(payload.get("rpm") or 0),
        daily_usd=float(payload.get("daily_usd") or 0),
        models=[str(m) for m in (payload.get("models") or [])])
    return {"ok": True, "key": key}


@app.patch("/admin/api/keys/{key_id}")
async def admin_update_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    payload = await request.json()
    ok = store.update_key(key_id, **payload)
    return {"ok": ok}


@app.delete("/admin/api/keys/{key_id}")
async def admin_delete_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    return {"ok": store.delete_key(key_id)}


@app.get("/admin/api/usage")
async def admin_usage(request: Request, limit: int = 50) -> dict[str, Any]:
    require_admin(request)
    return {"rows": store.recent_requests(min(max(limit, 1), 500))}


@app.get("/admin/api/export")
async def admin_export(request: Request) -> JSONResponse:
    require_admin(request)
    settings = store.settings_snapshot(mask_secrets=True)
    return JSONResponse(content={"version": VERSION, "settings": settings,
                                 "keys": [{**k, "key": mask(k["key"])} for k in store.list_keys()],
                                 "stats": store.stats()})
