"""SQLite-backed content-addressable cache for API responses.

Key = SHA-256 of (namespace, model_id, prompt_hash, extra_hash).
Value = JSON blob with response text + token usage.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .config import CACHE_DIR

_DB_PATH = CACHE_DIR / "cache.sqlite"
_LOCK = threading.Lock()


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_DB_PATH, isolation_level=None, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        "CREATE TABLE IF NOT EXISTS kv ("
        "  key TEXT PRIMARY KEY,"
        "  value TEXT NOT NULL,"
        "  created_at REAL NOT NULL"
        ")"
    )
    return c


def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def make_key(namespace: str, model_id: str, prompt: str, extra: str = "") -> str:
    return _hash(namespace, model_id, prompt, extra)


def get(key: str) -> dict[str, Any] | None:
    with _LOCK, _conn() as c:
        row = c.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def put(key: str, value: dict[str, Any]) -> None:
    import time
    with _LOCK, _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO kv(key, value, created_at) VALUES (?,?,?)",
            (key, json.dumps(value), time.time()),
        )
