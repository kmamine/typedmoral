"""Jev (TypeSafe API) and a generic `/v1/systemone` HTTP client for local servers.

Both send the same request (`model`, `state`, `questions={"decision": prompt.question}`), check
that the response's `model` is the pinned one, and parse with `base.parse_answer`.

JevAdapter: POST https://api.typesafe.ai/v1/systemone through `typesafe_sdk.TypeSafeClient`.
The key is read from TYPESAFE_API_KEY at call time and never stored. The SDK's own retries are
off; `base.with_backoff` retries 429/5xx and connection errors / timeouts from 1 s (or the
server's Retry-After), at most 6 tries, and counts 429s in `stats` (thread-safe).
Rate limits are unpublished: the runner should start at `max_concurrency = 5` and log
`stats["http_429"] / stats["calls"]`.

SystemOneHTTPAdapter: the same protocol over `requests`, for local reference servers such as the
GLiClass server in `scripts/gliclass_systemone_server.py` (start it with
`uv run uvicorn --app-dir scripts gliclass_systemone_server:app --port 8765`). That server
reports its checkpoint `revision` and `server` (the first 12 hex digits of the SHA-256 of its own
source file); the adapter checks both and puts both in `version`, so editing the server script
changes the cache key.

BasetenAdapter: Baseten's hosted `/v1/systemone`. The key is read from BASETEN_API_KEY at call
time and never stored. The model name ends in `-latest`, so `version` pins the deployment from the
`X-Baseten-Model-Version-Id` response header: another deployment raises VersionDrift and nothing
is cached. That header and the request id are kept in the raw response under `baseten_meta`.

OpenRouterAdapter: a hosted typed model (Jev 1.14) through OpenRouter's `/api/v1/systemone`; pins the
dated build the response reports and can fetch the draws of a prompt from worker threads.

VLLMSystemOneAdapter: an open decision model (vLLM-SR Decision 3.0) served by our own vLLM process
on `/v1/systemone` (scripts/run_d3_queue.sh starts it). vLLM reports no weight revision, so the
server is started from the snapshot folder of the pinned Hub commit, and loading checks that
`/v1/models` serves the model from `.../snapshots/<commit>` and that `/version` is the pinned vLLM
release. The cache version is `<commit>+vllm-<release>+<dtype>`. The URL comes from VLLM_S1_URL
(default http://127.0.0.1:8771).
"""
from __future__ import annotations

import os
from typing import Any, Callable

import requests
from pydantic import BaseModel, ConfigDict

from typedmoral.adapters.base import CallStats, SystemOneAdapter, VersionDrift, with_backoff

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
        self.stats = CallStats()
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
        raw = with_backoff(send, _classify_sdk, self.stats)
        _check_model(raw, self.version)
        return raw


def _sdk_version() -> str:
    try:
        from typesafe_sdk import __version__
        return __version__
    except ImportError:
        return "not installed"


def _classify_sdk(x: Any) -> tuple[bool, int | None, Any]:
    """(transient, status, headers) for an SDK result or exception."""
    if not isinstance(x, BaseException):
        return False, None, None
    from typesafe_sdk import TypeSafeAPIConnectionError, TypeSafeAPIError, TypeSafeAPITimeoutError

    if isinstance(x, (TypeSafeAPIConnectionError, TypeSafeAPITimeoutError)):
        return True, None, None
    if isinstance(x, TypeSafeAPIError):
        return False, x.status, x.headers
    return False, None, None


def _classify_requests(x: Any) -> tuple[bool, int | None, Any]:
    if isinstance(x, (requests.ConnectionError, requests.Timeout)):
        return True, None, None
    if isinstance(x, BaseException):
        return False, None, None
    return False, x.status_code, x.headers


class SystemOneHTTPAdapter(SystemOneAdapter):
    """Generic `/v1/systemone` client. `version` is `revision` when given (and then the response
    must report the same `revision`), else the model name. `server` pins the server script's
    hash: the response must report it and it is appended to `version`."""

    def __init__(self, base_url: str, model: str, revision: str | None = None,
                 server: str | None = None, timeout: float = 120.0, hardware: str = "local-server"):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.revision = revision
        self.server = server
        self.version = (revision or model) + (f"+server-{server}" if server else "")
        self.timeout = timeout
        self.hardware = hardware
        self.stats = CallStats()
        self.params = {"endpoint": f"{self.base_url}/v1/systemone", "revision": revision,
                       "server": server, "max_tries": 6, "backoff_start_s": 1.0}
        self._session = requests.Session()

    def request(self, prompt) -> dict:
        return {"model": self.name, **super().request(prompt)}

    def call(self, req: dict) -> dict:
        url = f"{self.base_url}/v1/systemone"
        resp = with_backoff(lambda: self._session.post(url, json=req, timeout=self.timeout),
                            _classify_requests, self.stats)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
        raw = resp.json()
        _check_model(raw, self.name)
        if self.revision is not None and raw.get("revision") != self.revision:
            raise VersionDrift(f"pinned revision {self.revision!r}, server reports "
                               f"{raw.get('revision')!r}")
        if self.server is not None and raw.get("server") != self.server:
            raise VersionDrift(f"pinned server script {self.server!r}, server reports "
                               f"{raw.get('server')!r}")
        return raw

    def close(self) -> None:
        self._session.close()


class BasetenAdapter(SystemOneAdapter):
    hardware = "api"
    URL = "https://inference.baseten.co/v1/systemone"

    def __init__(self, model: str, version: str, timeout: float = 120.0, session: Any = None):
        """`session` replaces the requests session (tests)."""
        self.name, self.version, self.timeout = model, version, timeout
        self.stats = CallStats()
        self.params = {"endpoint": self.URL, "max_tries": 6, "backoff_start_s": 1.0}
        self._session = session or requests.Session()

    def request(self, prompt) -> dict:
        return {"model": self.name, **super().request(prompt)}

    def call(self, req: dict) -> dict:
        key = os.environ.get("BASETEN_API_KEY", "").strip()
        if not key:
            raise RuntimeError("BASETEN_API_KEY is not set")
        auth = {"Authorization": f"Api-Key {key}"}
        resp = with_backoff(
            lambda: self._session.post(self.URL, json=req, headers=auth, timeout=self.timeout),
            _classify_requests, self.stats)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} from {self.URL}: {resp.text[:500]}")
        got = resp.headers.get("X-Baseten-Model-Version-Id")
        if got != self.version:
            raise VersionDrift(f"pinned deployment {self.version!r}, response came from {got!r}")
        raw = resp.json()
        _check_model(raw, self.name)
        raw["baseten_meta"] = {"model_version_id": got,
                               "model_id": resp.headers.get("X-Baseten-Model-Id"),
                               "request_id": resp.headers.get("X-Baseten-Request-Id")}
        return raw

    def close(self) -> None:
        self._session.close()


class VLLMSystemOneAdapter(SystemOneAdapter):
    hardware = "local-server"
    DEFAULT_URL = "http://127.0.0.1:8771"

    def __init__(self, model: str, revision: str, vllm: str, dtype: str,
                 check_server: bool = False, session: Any = None, timeout: float = 120.0):
        """`check_server` asks the server for its vLLM release and served snapshot before any call
        (the registry does this when it loads). `session` replaces the requests session (tests)."""
        self.name, self.revision, self.vllm, self.dtype = model, revision, vllm, dtype
        self.version = f"{revision}+vllm-{vllm}+{dtype}"
        self.base_url = os.environ.get("VLLM_S1_URL", self.DEFAULT_URL).rstrip("/")
        self.timeout = timeout
        self.stats = CallStats()
        self.params = {"endpoint": f"{self.base_url}/v1/systemone", "revision": revision,
                       "vllm": vllm, "dtype": dtype, "max_tries": 6, "backoff_start_s": 1.0}
        self._session = session or requests.Session()
        if check_server:
            self.check_server()

    def check_server(self) -> None:
        got = self._session.get(f"{self.base_url}/version", timeout=30).json().get("version")
        if got != self.vllm:
            raise VersionDrift(f"pinned vLLM {self.vllm!r}, server runs {got!r}")
        served = self._session.get(f"{self.base_url}/v1/models", timeout=30).json().get("data", [])
        entry = next((m for m in served if m.get("id") == self.name), None)
        if entry is None:
            raise VersionDrift(f"server does not serve {self.name!r}: "
                               f"{[m.get('id') for m in served]}")
        root = str(entry.get("root") or "").rstrip("/")
        if not root.endswith(f"snapshots/{self.revision}"):
            raise VersionDrift(f"pinned revision {self.revision!r}, server loaded "
                               f"{root.rsplit('/', 1)[-1]!r}")

    def request(self, prompt) -> dict:
        return {"model": self.name, **super().request(prompt)}

    def call(self, req: dict) -> dict:
        url = f"{self.base_url}/v1/systemone"
        resp = with_backoff(lambda: self._session.post(url, json=req, timeout=self.timeout),
                            _classify_requests, self.stats)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
        raw = resp.json()
        _check_model(raw, self.name)
        return raw

    def close(self) -> None:
        self._session.close()


# Bodies that OpenRouter returns when the upstream provider declines a prompt (seen 2026-11-30):
# OpenAI answers HTTP 502 "OpenAI refused to answer question ...", Google HTTP 400 "Input blocked".
REFUSAL_MARKERS = ("refused to answer", "Input blocked")


def _is_refusal(resp: Any) -> bool:
    status = getattr(resp, "status_code", None)
    return status in (400, 502) and any(m in (getattr(resp, "text", "") or "") for m in REFUSAL_MARKERS)


def _classify_openrouter(x: Any) -> tuple[bool, int | None, Any]:
    """As _classify_requests, but a provider refusal is final: retrying gives the same refusal."""
    if not isinstance(x, BaseException) and _is_refusal(x):
        return False, None, None   # no status: with_backoff retries every 5xx status it is given
    return _classify_requests(x)


class OpenRouterAdapter(SystemOneAdapter):
    """A hosted typed model through OpenRouter's System One endpoint (`POST /api/v1/systemone`,
    same body as Jev's). `name` is the OpenRouter model id (for example `typesafe/jev-1.14`) and
    `version` the dated build the response reports in `model` (for example
    `typesafe/jev-1.14-20261014`): any other build raises VersionDrift and nothing is cached. The
    key is read from OPENROUTER_API_KEY at call time and never stored. The response keeps
    OpenRouter's `id`, `provider` and `usage` (tokens and cost).

    `sample_draws(prompt, draws)` makes one request per missing draw, so the runner can fetch the
    draws of a non-deterministic model from worker threads (`run(..., workers=N)`, at most
    `max_concurrency`) without asking again for a draw that is already cached. Each thread uses
    its own HTTP session."""

    hardware = "api"
    URL = "https://openrouter.ai/api/v1/systemone"

    def __init__(self, model: str, version: str, decimals: int | None = None,
                 max_concurrency: int = 8, timeout: float = 120.0, session: Any = None):
        """`session` replaces the requests session in every thread (tests)."""
        import threading

        self.name, self.version, self.decimals = model, version, decimals
        self.max_concurrency, self.timeout = max_concurrency, timeout
        self.stats = CallStats()
        self.params = {"endpoint": self.URL, "max_tries": 6, "backoff_start_s": 1.0}
        self._fixed_session = session
        self._local = threading.local()

    def _session(self):
        if self._fixed_session is not None:
            return self._fixed_session
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
        return self._local.session

    def request(self, prompt, draw: int | None = None) -> dict:
        return {"model": self.name, **super().request(prompt)}

    def call(self, req: dict) -> dict:
        """The raw response; a refusal by the provider (REFUSAL_MARKERS in a 400 or 502 body) comes
        back as {"model": None, "refusal": {...}} so that it is cached and counted, not retried."""
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        auth = {"Authorization": f"Bearer {key}"}
        sess = self._session()
        resp = with_backoff(
            lambda: sess.post(self.URL, json=req, headers=auth, timeout=self.timeout),
            _classify_openrouter, self.stats)
        if resp.status_code != 200:
            if _is_refusal(resp):
                return {"model": None, "requested": self.name,
                        "refusal": {"status": resp.status_code, "message": resp.text[:500]}}
            raise RuntimeError(f"HTTP {resp.status_code} from {self.URL}: {resp.text[:500]}")
        raw = resp.json()
        _check_model(raw, self.version)
        return raw

    def parse(self, prompt, raw: dict):
        if isinstance(raw, dict) and "refusal" in raw:
            from typedmoral.adapters.base import Decision
            return Decision(probs={}, refused=True, raw=raw)
        return super().parse(prompt, raw)

    def sample_draws(self, prompt, draws) -> dict:
        """{draw: raw response} for the given draws, one request each."""
        return {d: self.call(self.request(prompt, d)) for d in draws}

    def sample_all(self, prompt, k: int = 1) -> list:
        return [self.call(self.request(prompt, d)) for d in range(k)]

    def close(self) -> None:
        if self._fixed_session is None and hasattr(self._local, "session"):
            self._local.session.close()
