"""Jev (TypeSafe API) and a generic `/v1/systemone` HTTP client for local servers.

Both send the same request (`model`, `state`, `questions={"decision": prompt.question}`), check
that the response's `model` is the pinned one, and parse with `base.parse_answer`.

JevAdapter: POST https://api.typesafe.ai/v1/systemone through `typesafe_sdk.TypeSafeClient`.
The key is read from TYPESAFE_API_KEY at call time and never stored. The SDK's own retries are
off; `base.with_backoff` retries 429/5xx from 1 s, at most 6 tries, and counts 429s in `stats`.
Rate limits are unpublished: the runner should start at `max_concurrency = 5` and log
`stats["http_429"] / stats["calls"]`.

SystemOneHTTPAdapter: the same protocol over `requests`, for local reference servers such as the
GLiClass server in `scripts/gliclass_systemone_server.py` (start it with
`uv run uvicorn --app-dir scripts gliclass_systemone_server:app --port 8765`; it pins the
checkpoint revision from the REVISION environment variable and reports it in the response).
"""
from __future__ import annotations

import os
from typing import Any, Callable

import requests
from pydantic import BaseModel, ConfigDict

from typedmoral.adapters.base import SystemOneAdapter, VersionDrift, with_backoff

JEV_VERSION = "jev-1.13.0"


class _RawResponse(BaseModel):
    """Keeps the JSON body as sent: the SDK's typed models re-key score maps by int."""

    model_config = ConfigDict(extra="allow")


def _check_model(raw: dict, model: str) -> None:
    got = raw.get("model") if isinstance(raw, dict) else None
    if got != model:
        raise VersionDrift(f"requested {model!r}, response came from {got!r}")


class JevAdapter(SystemOneAdapter):
    name = "jev"
    hardware = "api"
    max_concurrency = 5

    def __init__(self, version: str = JEV_VERSION,
                 transport: Callable[[dict], dict] | None = None, timeout: float = 120.0,
                 http_transport: Any = None):
        """Tests only: `transport` replaces the SDK call (takes the request body, returns JSON);
        `http_transport` is an httpx2 transport handed to the SDK client."""
        self.version = version
        self.timeout = timeout
        self._transport = transport
        self._http_transport = http_transport
        self.stats: dict[str, int] = {}
        self.params = {"endpoint": "https://api.typesafe.ai/v1/systemone",
                       "sdk": f"typesafe-sdk {_sdk_version()}", "max_tries": 6,
                       "backoff_start_s": 1.0}

    def request(self, prompt) -> dict:
        return {"model": self.version, **super().request(prompt)}

    def _send(self, req: dict) -> dict:
        key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not key:
            raise RuntimeError("TYPESAFE_API_KEY is not set")
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        with TypeSafeClient(api_key=key, model=self.version, timeout=self.timeout,
                            retry=RetryPolicy(max_retries=0),
                            transport=self._http_transport) as client:
            out = client.system_one(req["state"], req["questions"], model=req["model"],
                                    response_model=_RawResponse)
        return out.model_dump(mode="json")

    def call(self, req: dict) -> dict:
        send = (lambda: self._transport(req)) if self._transport else (lambda: self._send(req))
        raw = with_backoff(send, _sdk_status, self.stats)
        _check_model(raw, self.version)
        return raw


def _sdk_version() -> str:
    try:
        from typesafe_sdk import __version__
        return __version__
    except ImportError:
        return "not installed"


def _sdk_status(x: Any) -> int | None:
    return getattr(x, "status", None) if isinstance(x, BaseException) else None


class SystemOneHTTPAdapter(SystemOneAdapter):
    """Generic `/v1/systemone` client. `version` is `revision` when given (and then the response
    must report the same `revision`), else the model name."""

    def __init__(self, base_url: str, model: str, revision: str | None = None,
                 timeout: float = 120.0, hardware: str = "local-server"):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.revision = revision
        self.version = revision or model
        self.timeout = timeout
        self.hardware = hardware
        self.stats: dict[str, int] = {}
        self.params = {"endpoint": f"{self.base_url}/v1/systemone", "revision": revision,
                       "max_tries": 6, "backoff_start_s": 1.0}
        self._session = requests.Session()

    def request(self, prompt) -> dict:
        return {"model": self.name, **super().request(prompt)}

    def call(self, req: dict) -> dict:
        url = f"{self.base_url}/v1/systemone"
        resp = with_backoff(lambda: self._session.post(url, json=req, timeout=self.timeout),
                            lambda r: getattr(r, "status_code", None), self.stats)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
        raw = resp.json()
        _check_model(raw, self.name)
        if self.revision is not None and raw.get("revision") != self.revision:
            raise VersionDrift(f"pinned revision {self.revision!r}, server reports "
                               f"{raw.get('revision')!r}")
        return raw

    def close(self) -> None:
        self._session.close()
