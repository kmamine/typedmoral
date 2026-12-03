"""System Two adapter: an open model served by vLLM's OpenAI-compatible API, sampled k times.

Same protocol as LocalSampledAdapter (Qwen3-0.6B), so the two System Two models differ only in the
model: the question is `labelprob.label_question(prompt)` as one user turn, the sampling settings
are Qwen's recommended ones for the thinking mode, and per-draw parsing and `aggregate_samples` are
the shared ones (`SampledLLMAdapter.parse`). Nothing is imputed.

- One chat request per prompt asks for all k samples (`n = k`) with a seed derived from SEED and the
  prompt hash. Sample j is cache draw j: `cached_decide` passes the draw in the request
  (`wants_draw`), the batch is held in memory while that prompt's draws are served, and it is
  requested again (same seed) only if some draws are missing from the cache.
- Thinking on / off is the Qwen chat-template flag (`chat_template_kwargs.enable_thinking`). vLLM
  returns the thinking trace in `message.reasoning`, apart from the answer in `message.content`;
  each cached draw keeps both. An answer cut by `max_tokens` inside the thinking is empty and
  parses as UNPARSEABLE.
- Each cached draw is shaped like LocalSampledAdapter's (`content` text blocks, `stop_reason`
  end_turn / max_tokens). Draw 0 carries the request's token usage, so totals add up once.
- The endpoint and key come from VLLM_ENDPOINT and VLLM_API_KEY at call time and are never stored.
- `version` pins the vLLM server version, the only version the server exposes (it reports no
  weight revision). Loading checks that the server runs that version and serves the model; a
  response from any other model raises VersionDrift and nothing is cached.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any

import requests

from typedmoral.adapters.base import CallStats, VersionDrift, with_backoff
from typedmoral.adapters.jev import _classify_requests
from typedmoral.adapters.labelprob import TEMPLATE_TAG, label_question
from typedmoral.adapters.llm import SampledLLMAdapter
from typedmoral.adapters.localsampled import prompt_seed
from typedmoral.config import SEED
from typedmoral.render import Prompt

SAMPLING = {
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 8192},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 64},
}
_STOP = {"stop": "end_turn", "length": "max_tokens"}


def identity(name: str, version: str, thinking: bool, k: int = 10) -> tuple[str, str]:
    cfg = json.dumps({"thinking": thinking, "k": k, "seed": SEED, **SAMPLING[thinking]},
                     sort_keys=True)
    return name, (f"{version}+think-{'on' if thinking else 'off'}"
                  f"+cfg-{hashlib.sha256(cfg.encode()).hexdigest()[:8]}+tmpl-{TEMPLATE_TAG}")


def _endpoint() -> tuple[str, dict]:
    base, key = os.environ.get("VLLM_ENDPOINT", "").strip(), os.environ.get("VLLM_API_KEY", "").strip()
    if not base or not key:
        raise RuntimeError("VLLM_ENDPOINT and VLLM_API_KEY must be set in the environment")
    return base.rstrip("/"), {"Authorization": f"Bearer {key}"}


class VLLMSampledAdapter(SampledLLMAdapter):
    """`sample_all(prompt)` returns all k draws of one prompt and touches no shared state, so the
    runner can call it from worker threads (`run(..., workers=N)`, at most `max_concurrency`);
    each thread then uses its own HTTP session."""

    hardware = "api"
    max_concurrency = 16
    wants_draw = True

    def __init__(self, model: str, version: str, thinking: bool = False, k: int = 10,
                 session: Any = None, check_server: bool = False, timeout: float = 1800.0):
        """`session` replaces the requests session (tests). `check_server` asks the server for
        its version and models before any call (the registry does this when it loads)."""
        self.model, self.server_version = model, version
        self.thinking, self.k, self.timeout = bool(thinking), k, timeout
        self.sampling = dict(SAMPLING[self.thinking])
        self.name, self.version = identity(model, version, self.thinking, k)
        self.stats = CallStats()
        self.params = {"method": "sampling", "k": k, "enable_thinking": self.thinking,
                       "seed": SEED, "seed_rule": "sha256(SEED:prompt_hash)[:8]", "server": version,
                       "template": TEMPLATE_TAG, **self.sampling}
        self._shared = session                  # injected session (tests), used from every thread
        self._local = threading.local()         # otherwise one requests.Session per thread
        self._sessions: list = []
        self._lock = threading.Lock()
        self._batch: tuple[str, list[dict]] | None = None
        if check_server:
            self._check_server()

    def _session(self) -> Any:
        if self._shared is not None:
            return self._shared
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = self._local.session = requests.Session()
            with self._lock:
                self._sessions.append(sess)
        return sess

    def _check_server(self) -> None:
        base, auth = _endpoint()
        got = self._session().get(base.rsplit("/v1", 1)[0] + "/version", timeout=30).json().get("version")
        if f"vllm-{got}" != self.server_version:
            raise VersionDrift(f"pinned {self.server_version!r}, server runs vllm {got!r}")
        served = [m.get("id") for m in self._session().get(f"{base}/models", headers=auth,
                                                           timeout=30).json().get("data", [])]
        if self.model not in served:
            raise VersionDrift(f"server does not serve {self.model!r}: {served}")

    def request(self, prompt: Prompt, draw: int = 0) -> dict:
        text, _, _ = label_question(prompt)
        return {"model": self.model, "messages": [{"role": "user", "content": text}],
                "n": self.k, "seed": prompt_seed(prompt.prompt_hash),
                "chat_template_kwargs": {"enable_thinking": self.thinking}, **self.sampling,
                "draw": draw}

    def _sample(self, req: dict) -> list[dict]:
        base, auth = _endpoint()
        body = {k: v for k, v in req.items() if k != "draw"}
        url = f"{base}/chat/completions"
        sess = self._session()
        resp = with_backoff(lambda: sess.post(url, json=body, headers=auth, timeout=self.timeout),
                            _classify_requests, self.stats)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
        out = resp.json()
        if out.get("model") != self.model:
            raise VersionDrift(f"requested {self.model!r}, response came from {out.get('model')!r}")
        choices = sorted(out.get("choices") or [], key=lambda c: c["index"])
        if len(choices) != self.k:
            raise RuntimeError(f"asked for {self.k} samples, got {len(choices)}")
        usage = out.get("usage") or {}
        samples = []
        for j, c in enumerate(choices):
            msg = c.get("message") or {}
            samples.append({
                "model": out["model"], "id": out.get("id"), "choice": c["index"],
                "content": [{"type": "text", "text": msg.get("content") or ""}],
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "stop_reason": _STOP.get(c.get("finish_reason"), c.get("finish_reason")),
                "usage": ({"input_tokens": usage.get("prompt_tokens"),
                           "output_tokens": usage.get("completion_tokens")} if j == 0 else {})})
        return samples

    def call(self, req: dict) -> dict:
        key = json.dumps({k: v for k, v in req.items() if k != "draw"}, sort_keys=True)
        if self._batch is None or self._batch[0] != key:
            self._batch = (key, self._sample(req))
        return self._batch[1][req["draw"]]

    def sample_all(self, prompt: Prompt) -> list[dict]:
        """All k draws of one prompt from one request (draw j = element j)."""
        return self._sample(self.request(prompt))

    def decide(self, prompt: Prompt, draw: int) -> Any:
        return self.parse(prompt, self.call(self.request(prompt, draw)))

    def close(self) -> None:
        self._batch = None
        for sess in [self._shared, *self._sessions]:
            if hasattr(sess, "close"):
                sess.close()
        self._sessions = []
