"""SQLite response cache and call log.

Every model response is stored keyed by (model, version, prompt_hash, draw).
A stored key is never overwritten. Credentials are refused at write time.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ENV_KEYS = (
    "TYPESAFE_API_KEY",
    "ANTHROPIC_API_KEY",
    "AI_GATEWAY_API_KEY",
    "FASTINO_API_KEY",
    "BASETEN_API_KEY",
    "VLLM_API_KEY",
)
_FORBIDDEN_KEYS = {"authorization", "api_key", "apikey", "x-api-key", "headers"}
_SK = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}")   # not inside words like risk-reduction
_BEARER = re.compile(r"\bbearer\s+[A-Za-z0-9\-._~+/]{20,}=*", re.I)
_API_KEY_HEADER = re.compile(r"\bapi-key\s+\S{8,}", re.I)  # Baseten's auth header
_MIN_ENV_LEN = 8

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    model TEXT NOT NULL,
    version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    draw INTEGER NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    params_json TEXT NOT NULL,
    called_at TEXT NOT NULL,
    hardware TEXT,
    PRIMARY KEY (model, version, prompt_hash, draw)
)
"""


class CacheConflict(Exception):
    """put() on a key that already exists."""


def _find_secret(obj: Any, path: str, env_vals: list[str]) -> str | None:
    """Return the key path of a suspected secret, never the value."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if str(k).lower() in _FORBIDDEN_KEYS:
                return p
            if _secret_string(str(k), env_vals):
                return f"{path}.<key>"
            hit = _find_secret(v, p, env_vals)
            if hit:
                return hit
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hit = _find_secret(v, f"{path}[{i}]", env_vals)
            if hit:
                return hit
    elif isinstance(obj, str):
        if _secret_string(obj, env_vals):
            return path
    return None


def _secret_string(text: str, env_vals: list[str]) -> bool:
    return bool(_BEARER.search(text) or _SK.search(text) or _API_KEY_HEADER.search(text)
                or any(e in text for e in env_vals))


class ResponseCache:
    """Single-writer response cache.

    Worker threads only make API calls; the runner's main thread performs every
    get/put on one instance. Do not share an instance across threads. If two
    processes write the same key, the second put raises CacheConflict (WAL
    serialises writers); callers treat that as "already cached".
    Usable as a context manager, which closes the connection.
    """

    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def get(self, model: str, version: str, prompt_hash: str, draw: int) -> dict | None:
        row = self._conn.execute(
            "SELECT response_json FROM responses WHERE model=? AND version=? "
            "AND prompt_hash=? AND draw=?",
            (model, version, prompt_hash, draw),
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def put(
        self,
        model: str,
        version: str,
        prompt_hash: str,
        draw: int,
        request: dict,
        response: dict,
        params: dict,
        hardware: str | None = None,
    ) -> None:
        env_vals = [v for k in ENV_KEYS if len(v := os.environ.get(k, "")) >= _MIN_ENV_LEN]
        for name, obj in (
            ("request", request), ("response", response), ("params", params),
            ("model", model), ("version", version), ("prompt_hash", prompt_hash),
            ("hardware", hardware),
        ):
            hit = _find_secret(obj, name, env_vals)
            if hit:
                raise ValueError(f"refusing to cache credential-like data at {hit}")
        called_at = datetime.now(timezone.utc).isoformat()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO responses (model, version, prompt_hash, draw, request_json, "
                    "response_json, params_json, called_at, hardware) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        model, version, prompt_hash, draw,
                        json.dumps(request), json.dumps(response), json.dumps(params),
                        called_at, hardware,
                    ),
                )
        except sqlite3.IntegrityError as e:
            if "UNIQUE" not in str(e) and "PRIMARY KEY" not in str(e):
                raise
            raise CacheConflict(
                f"already cached: {model}/{version}/{prompt_hash}/{draw}"
            ) from e

    @staticmethod
    def _where(model: str | None, version: str | None) -> tuple[str, list]:
        conds, args = [], []
        if model is not None:
            conds.append("model=?")
            args.append(model)
        if version is not None:
            conds.append("version=?")
            args.append(version)
        return (" WHERE " + " AND ".join(conds)) if conds else "", args

    def count(self, model: str | None = None, version: str | None = None) -> int:
        where, args = self._where(model, version)
        return self._conn.execute(f"SELECT COUNT(*) FROM responses{where}", args).fetchone()[0]

    def iter_rows(
        self, model: str | None = None, version: str | None = None
    ) -> Iterator[dict]:
        where, args = self._where(model, version)
        cur = self._conn.execute(
            "SELECT model, version, prompt_hash, draw, request_json, response_json, "
            f"params_json, called_at, hardware FROM responses{where} "
            "ORDER BY model, version, prompt_hash, draw",
            args,
        )
        for m, v, h, d, rq, rs, pa, ts, hw in cur.fetchall():
            yield {
                "model": m, "version": v, "prompt_hash": h, "draw": d,
                "request": json.loads(rq), "response": json.loads(rs),
                "params": json.loads(pa), "called_at": ts, "hardware": hw,
            }

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
