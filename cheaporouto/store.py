"""SQLite persistence for settings, API keys, and request history."""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
DB_PATH = DATA_DIR / "cheaporouto.db"

SCHEMA = """
create table if not exists settings (k text primary key, v text not null);
create table if not exists api_keys (
    id integer primary key autoincrement,
    name text not null,
    key text not null unique,
    rpm integer not null default 0,
    daily_usd real not null default 0,
    models text not null default '[]',
    enabled integer not null default 1,
    created_at real not null
);
create table if not exists requests (
    id integer primary key autoincrement,
    ts real not null,
    key_id integer,
    alias text,
    model text,
    provider text,
    mode text,
    in_tokens integer default 0,
    cached_tokens integer default 0,
    out_tokens integer default 0,
    cost real default 0,
    alt_cost real default 0,
    ms integer default 0
);
create index if not exists idx_requests_ts on requests(ts);
create index if not exists idx_requests_key on requests(key_id, ts);
create table if not exists cache_rates (
    provider text not null,
    model text not null,
    cache_share real not null default 0,
    out_ratio real not null default 0,
    samples integer not null default 0,
    updated_at real not null,
    primary key (provider, model)
);
create table if not exists stickiness (
    model text not null,
    session text not null,
    provider text not null,
    updated_at real not null,
    primary key (model, session)
);
create index if not exists idx_stickiness_updated on stickiness(updated_at);
"""

DEFAULTS: dict[str, Any] = {
    "upstream_url": "https://openrouter.ai/api/v1",
    "upstream_key": "",
    "referer": "https://github.com/cheaporouto/cheaporouto",
    "title": "CheapoRouto",
    "routing_mode": "auto",
    "fixed_order": [],
    "top_n": 3,
    "allow_fp4": True,
    "min_uptime": 95,
    "price_ttl": 600,
    "whitelist": [],
    "blacklist": [],
    "aliases": {},
    "admin_token": "",
    "cache_share": 0.3,
    "out_ratio": 0.005,
    "learn_samples": 0,
}

SECRET_KEYS = {"upstream_key", "admin_token"}


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("pragma journal_mode=wal")
    return conn


def init() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        for key, value in DEFAULTS.items():
            conn.execute("insert or ignore into settings (k, v) values (?, ?)", (key, json.dumps(value)))
    # Older installs seeded an optimistic 0.95 global prior. If nothing has been
    # learned yet, move it to the pessimistic cold-start value.
    if int(get("learn_samples") or 0) == 0 and float(get("cache_share") or 0) == 0.95:
        put("cache_share", 0.3)
    token_file = DATA_DIR / "admin_token.txt"
    if not get("admin_token"):
        token = "cr_admin_" + secrets.token_urlsafe(24)
        put("admin_token", token)
        token_file.write_text(token + "\n")
        os.chmod(token_file, 0o600)


def get(key: str, default: Any = None) -> Any:
    with connect() as conn:
        row = conn.execute("select v from settings where k = ?", (key,)).fetchone()
    if row is None:
        return DEFAULTS.get(key, default) if default is None else default
    try:
        return json.loads(row["v"])
    except json.JSONDecodeError:
        return default


def put(key: str, value: Any) -> None:
    with connect() as conn:
        conn.execute(
            "insert into settings (k, v) values (?, ?) on conflict(k) do update set v = excluded.v",
            (key, json.dumps(value)),
        )


def settings_snapshot(mask_secrets: bool = True) -> dict[str, Any]:
    with connect() as conn:
        rows = conn.execute("select k, v from settings").fetchall()
    out: dict[str, Any] = {}
    for row in rows:
        try:
            out[row["k"]] = json.loads(row["v"])
        except json.JSONDecodeError:
            out[row["k"]] = None
    if mask_secrets:
        for key in SECRET_KEYS:
            value = out.get(key) or ""
            out[key] = ("***" + value[-4:]) if value else ""
            out[key + "_set"] = bool(value)
    return out


def create_key(name: str, rpm: int = 0, daily_usd: float = 0, models: list[str] | None = None) -> dict[str, Any]:
    token = "sk-cr-" + secrets.token_urlsafe(28)
    with connect() as conn:
        cur = conn.execute(
            "insert into api_keys (name, key, rpm, daily_usd, models, enabled, created_at) "
            "values (?, ?, ?, ?, ?, 1, ?)",
            (name or "key", token, int(rpm or 0), float(daily_usd or 0), json.dumps(models or []), time.time()),
        )
        key_id = cur.lastrowid
    return {"id": key_id, "name": name, "key": token, "rpm": rpm, "daily_usd": daily_usd,
            "models": models or [], "enabled": True}


def list_keys() -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("select * from api_keys order by id").fetchall()
    return [_key_row(row) for row in rows]


def _key_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "key": row["key"],
        "rpm": row["rpm"],
        "daily_usd": row["daily_usd"],
        "models": json.loads(row["models"] or "[]"),
        "enabled": bool(row["enabled"]),
        "created_at": row["created_at"],
    }


def find_key(token: str) -> dict[str, Any] | None:
    if not token:
        return None
    with connect() as conn:
        row = conn.execute("select * from api_keys where key = ?", (token,)).fetchone()
    return _key_row(row) if row else None


def update_key(key_id: int, **fields: Any) -> bool:
    allowed = {"name", "rpm", "daily_usd", "models", "enabled"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    if "models" in updates:
        updates["models"] = json.dumps(updates["models"] or [])
    if "enabled" in updates:
        updates["enabled"] = 1 if updates["enabled"] else 0
    clause = ", ".join("%s = ?" % k for k in updates)
    with connect() as conn:
        cur = conn.execute("update api_keys set %s where id = ?" % clause,
                           (*updates.values(), key_id))
    return cur.rowcount > 0


def delete_key(key_id: int) -> bool:
    with connect() as conn:
        cur = conn.execute("delete from api_keys where id = ?", (key_id,))
    return cur.rowcount > 0


def spend_today(key_id: int) -> float:
    start = time.time() - 86400
    with connect() as conn:
        row = conn.execute(
            "select coalesce(sum(cost), 0) as s from requests where key_id = ? and ts >= ?",
            (key_id, start)).fetchone()
    return float(row["s"] or 0.0)


def record_request(**fields: Any) -> None:
    with connect() as conn:
        conn.execute(
            "insert into requests (ts, key_id, alias, model, provider, mode, in_tokens, cached_tokens,"
            " out_tokens, cost, alt_cost, ms) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (time.time(), fields.get("key_id"), fields.get("alias"), fields.get("model"),
             fields.get("provider"), fields.get("mode"), fields.get("in_tokens", 0),
             fields.get("cached_tokens", 0), fields.get("out_tokens", 0),
             fields.get("cost", 0.0), fields.get("alt_cost", 0.0), fields.get("ms", 0)),
        )


# --------------------------------------------------------------------------- learned cache rates

def get_cache_rate(provider: str, model: str) -> dict[str, Any] | None:
    """Learned EWMA cache-hit rate for one (provider, model) pair."""
    with connect() as conn:
        row = conn.execute(
            "select * from cache_rates where provider = ? and model = ?", (provider, model)).fetchone()
    return dict(row) if row else None


def cache_rates_for_model(model: str) -> dict[str, dict[str, Any]]:
    """All learned rates for a model, keyed by provider slug."""
    with connect() as conn:
        rows = conn.execute("select * from cache_rates where model = ?", (model,)).fetchall()
    return {row["provider"]: dict(row) for row in rows}


def put_cache_rate(provider: str, model: str, cache_share: float, out_ratio: float,
                   samples: int) -> None:
    with connect() as conn:
        conn.execute(
            "insert into cache_rates (provider, model, cache_share, out_ratio, samples, updated_at)"
            " values (?, ?, ?, ?, ?, ?)"
            " on conflict(provider, model) do update set cache_share = excluded.cache_share,"
            " out_ratio = excluded.out_ratio, samples = excluded.samples, updated_at = excluded.updated_at",
            (provider, model, float(cache_share), float(out_ratio), int(samples), time.time()),
        )


def cache_rates(limit: int = 100) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "select * from cache_rates order by updated_at desc limit ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


# --------------------------------------------------------------------------- provider stickiness

def get_sticky(model: str, session: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(
            "select * from stickiness where model = ? and session = ?", (model, session)).fetchone()
    return dict(row) if row else None


def put_sticky(model: str, session: str, provider: str) -> None:
    with connect() as conn:
        conn.execute(
            "insert into stickiness (model, session, provider, updated_at) values (?, ?, ?, ?)"
            " on conflict(model, session) do update set provider = excluded.provider,"
            " updated_at = excluded.updated_at",
            (model, session, provider, time.time()),
        )


def delete_sticky(model: str, session: str) -> None:
    with connect() as conn:
        conn.execute("delete from stickiness where model = ? and session = ?", (model, session))


def prune_sticky(ttl: float) -> None:
    """Drop stickiness entries idle for longer than ttl seconds."""
    with connect() as conn:
        conn.execute("delete from stickiness where updated_at < ?", (time.time() - ttl,))


def recent_requests(limit: int = 50) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("select * from requests order by id desc limit ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def stats() -> dict[str, Any]:
    day_ago = time.time() - 86400
    with connect() as conn:
        total = conn.execute(
            "select count(*) c, coalesce(sum(cost),0) cost, coalesce(sum(alt_cost),0) alt,"
            " coalesce(sum(in_tokens),0) tin, coalesce(sum(cached_tokens),0) tcached,"
            " coalesce(sum(out_tokens),0) tout from requests").fetchone()
        day = conn.execute(
            "select count(*) c, coalesce(sum(cost),0) cost, coalesce(sum(alt_cost),0) alt"
            " from requests where ts >= ?", (day_ago,)).fetchone()
        providers = conn.execute(
            "select provider, count(*) c from requests where provider is not null"
            " group by provider order by c desc limit 8").fetchall()
    tin = total["tin"] or 0
    return {
        "requests": total["c"],
        "spend_usd": round(total["cost"], 6),
        "spend_if_default_usd": round(total["alt"], 6),
        "saved_usd": round((total["alt"] or 0) - (total["cost"] or 0), 6),
        "input_tokens": tin,
        "cached_tokens": total["tcached"] or 0,
        "output_tokens": total["tout"] or 0,
        "observed_cache_share": round((total["tcached"] or 0) / tin, 4) if tin else None,
        "effective_usd_per_m_input": round((total["cost"] or 0) / (tin / 1e6), 6) if tin else None,
        "requests_24h": day["c"],
        "spend_24h_usd": round(day["cost"], 6),
        "saved_24h_usd": round((day["alt"] or 0) - (day["cost"] or 0), 6),
        "top_providers": [{"provider": r["provider"], "requests": r["c"]} for r in providers],
    }
