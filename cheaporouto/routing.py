"""Cache-aware endpoint ranking. Pure functions plus a TTL price cache."""

from __future__ import annotations

import time
from typing import Any

import httpx

FP4_QUANTS = {"fp4", "mxfp4", "int4", "q4_0", "awq"}
MODES = ("auto", "cheapest", "balanced", "quality", "fastest", "fixed")

_prices: dict[str, dict[str, Any]] = {}


def _p50(value: Any) -> float:
    """OpenRouter reports throughput/latency as percentile dicts; use the median."""
    if isinstance(value, dict):
        value = value.get("p50")
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def slug_of(endpoint: dict[str, Any]) -> str:
    tag = endpoint.get("tag") or ""
    if "/" in tag:
        return tag.split("/", 1)[0]
    return (endpoint.get("provider_name") or "").strip().lower().replace(" ", "-")


def cache_read_price(pricing: dict[str, Any], prompt: float) -> float:
    """Provider cache-read price, falling back to the full input price.

    OpenRouter exposes this as ``input_cache_read``; some upstreams use
    ``cache_read`` or ``cached_input``. Providers without cache pricing bill
    cached tokens at the normal input rate.
    """
    for key in ("input_cache_read", "cache_read", "cached_input"):
        raw = pricing.get(key)
        if raw:
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
    return prompt


def effective_cost(endpoint: dict[str, Any], cache_share: float, out_ratio: float) -> float | None:
    """USD per 1M input tokens at the given token mix, output folded in."""
    pricing = endpoint.get("pricing") or {}
    try:
        prompt = float(pricing["prompt"])
        completion = float(pricing["completion"])
    except (KeyError, TypeError, ValueError):
        return None
    cache = cache_read_price(pricing, prompt)
    return 1e6 * (
        (1.0 - cache_share) * prompt
        + cache_share * cache
        + out_ratio * completion
    )


def normalize(endpoint: dict[str, Any], cache_share: float, out_ratio: float) -> dict[str, Any] | None:
    cost = effective_cost(endpoint, cache_share, out_ratio)
    if cost is None:
        return None
    pricing = endpoint["pricing"]
    prompt = float(pricing["prompt"])
    cache = cache_read_price(pricing, prompt)
    return {
        "slug": slug_of(endpoint),
        "name": endpoint.get("provider_name"),
        "full": endpoint.get("tag"),
        "quant": endpoint.get("quantization"),
        "uptime": _p50(endpoint.get("uptime_last_1d")) or None,
        "throughput": _p50(endpoint.get("throughput_last_30m")),
        "latency": _p50(endpoint.get("latency_last_30m")),
        "implicit_cache": bool(endpoint.get("supports_implicit_caching")),
        "prompt_usd_m": round(prompt * 1e6, 4),
        "cache_usd_m": round(cache * 1e6, 4),
        "completion_usd_m": round(float(pricing["completion"]) * 1e6, 4),
        "effective_usd_m": round(cost, 6),
        "cache_share": round(cache_share, 6),
        "out_ratio": round(out_ratio, 6),
        "status": endpoint.get("status"),
    }


def auto_quality_weight(cache_share: float, out_ratio: float) -> float:
    """How much quality (non-fp4, healthy) matters, 0..1.

    Cache-heavy agent traffic is cheap, repetitive and tolerant of quantised
    rehosts, so weight stays low. Uncached, output-heavy traffic (long writing,
    reasoning) pays for quality, so weight climbs.
    """
    q_cache = max(0.0, min(1.0, (0.85 - cache_share) / 0.85))
    q_out = max(0.15, min(1.0, out_ratio / 0.05))
    return round(q_cache * q_out, 3)


def rank(rows: list[dict[str, Any]], mode: str, *, cache_share: float, out_ratio: float,
         allow_fp4: bool, min_uptime: float, fixed_order: list[str] | None = None) -> list[dict[str, Any]]:
    """Filter, score and sort normalized endpoints. Cheapest first."""
    kept: list[dict[str, Any]] = []
    for row in rows:
        quant = (row.get("quant") or "").lower()
        if quant in FP4_QUANTS and not allow_fp4:
            continue
        if (row.get("uptime") or 100) < min_uptime:
            continue
        if row.get("status") not in (None, 0):
            continue
        if cache_share > 0.5 and not row.get("implicit_cache"):
            continue
        row = dict(row)
        row["score"] = row["effective_usd_m"]
        kept.append(row)

    if not kept:
        return []

    q = auto_quality_weight(cache_share, out_ratio)
    for row in kept:
        quant = (row.get("quant") or "").lower()
        is_fp4 = quant in FP4_QUANTS
        uptime = row.get("uptime") or 100
        latency = row.get("latency") or 0.0
        throughput = row.get("throughput") or 0.0
        cost = row["effective_usd_m"]

        if mode == "cheapest":
            row["score"] = cost
            row["why"] = "lowest effective cost"
        elif mode == "quality":
            row["score"] = cost * (2.5 if is_fp4 else 1.0) * (1 + 0.5 * (1 - uptime / 100))
            row["why"] = "fp4 penalised" if is_fp4 else "full precision preferred"
        elif mode == "balanced":
            row["score"] = cost * (1 + 1.5 * (1 - uptime / 100) + (0.25 if is_fp4 else 0)) * (1 + 0.02 * latency)
            row["why"] = "cost weighted against health"
        elif mode == "fastest":
            base = cost
            speed = throughput if throughput > 1 else 25.0
            row["score"] = base * (60.0 / max(speed, 1.0)) * (1 + 2 * (1 - uptime / 100))
            row["why"] = "throughput first" if throughput else "no throughput data, cost proxy"
        elif mode == "fixed":
            order = fixed_order or []
            try:
                row["score"] = float(order.index(row["slug"]))
                row["why"] = "pinned position %d" % (order.index(row["slug"]) + 1)
            except ValueError:
                row["score"] = 1e6 + cost
                row["why"] = "unpinned"
        else:  # auto
            row["score"] = cost * (1 + q * (2.0 * (1 if is_fp4 else 0) + 1.2 * (1 - uptime / 100)))
            row["why"] = "auto (quality weight %.2f)" % q

    kept.sort(key=lambda r: (r["score"], r["effective_usd_m"]))
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in kept:
        if row["slug"] in seen:
            continue
        seen.add(row["slug"])
        out.append(row)
    return out


async def fetch_endpoints(client: httpx.AsyncClient, upstream_url: str, api_key: str,
                          model: str, ttl: int, force: bool = False) -> list[dict[str, Any]]:
    cached = _prices.get(model)
    if cached and not force and time.time() - cached["at"] < ttl:
        return cached["rows"]
    url = "%s/models/%s/endpoints" % (upstream_url.rstrip("/"), model)
    try:
        resp = await client.get(url, headers={"Authorization": "Bearer " + api_key}, timeout=30)
        resp.raise_for_status()
        endpoints = resp.json()["data"]["endpoints"]
    except Exception:
        if cached:
            return cached["rows"]
        return []
    _prices[model] = {"at": time.time(), "rows": endpoints}
    return endpoints


def clear_cache() -> None:
    _prices.clear()
