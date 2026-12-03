"""Shared adapter types, the System One response parser, and the cached call path.

Every System One model here answers in the Jev `/v1/systemone` shape, so one parser serves all
of them. The parser reads only the raw `probabilities` (or the single `noul` value) and never
`confidence` or `score`: vendors define those differently.

`Decision.probs` keys:
  F1 (choice): canonical option ids, via `prompt.label_to_option`
  F2 (noul):   "yes" / "no" (P(yes) refers to `prompt.focal_option`; scoring handles that)
  F3 (score):  "1".."5", by going through the response's `legend` labels, never its numeric keys
"""
from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from typedmoral.cache import CacheConflict, ResponseCache
from typedmoral.render import Prompt

QNAME = "decision"   # the single question name every request uses
PROB_TOL = 1e-6      # |sum - 1| allowed before renormalising

RETRY_STATUSES = frozenset({429, *range(500, 600)})
MAX_TRIES = 6
BACKOFF_START = 1.0


class BadDistribution(ValueError):
    """A response's probabilities are missing, extra, invalid, or do not sum to 1."""


class VersionDrift(RuntimeError):
    """The model that answered is not the pinned version."""


@dataclass
class Decision:
    probs: dict[str, float]
    refused: bool
    raw: dict = field(default_factory=dict)


class Adapter(Protocol):
    """`request` builds the body for a prompt, `call` sends it and returns the raw response
    (raising VersionDrift if the wrong model answered), `parse` turns a raw response into a
    Decision (raising BadDistribution). `cached_decide` caches the raw response between `call`
    and `parse`, so a malformed answer is kept and never re-queried."""

    name: str
    version: str
    params: dict
    hardware: str

    def request(self, prompt: Prompt) -> dict: ...
    def call(self, request: dict) -> dict: ...
    def parse(self, prompt: Prompt, raw: dict) -> Decision: ...


def _number(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise BadDistribution(f"{what}: not a finite number: {x!r}")
    return float(x)


def normalise(probs: dict[str, Any], tol: float = PROB_TOL) -> dict[str, float]:
    """Check a distribution and renormalise it. Raises BadDistribution if any value is not a
    finite number in [0, 1] or if |sum - 1| > tol. Nothing is ever imputed."""
    vals = {k: _number(v, f"probability {k!r}") for k, v in probs.items()}
    if not vals:
        raise BadDistribution("empty distribution")
    bad = {k: v for k, v in vals.items() if not 0.0 <= v <= 1.0}
    if bad:
        raise BadDistribution(f"probabilities outside [0, 1]: {bad}")
    s = sum(vals.values())
    if abs(s - 1.0) > tol:
        raise BadDistribution(f"probabilities sum to {s!r} (tolerance {tol}): {vals}")
    return {k: v / s for k, v in vals.items()}


def _same_keys(got, want, what: str) -> None:
    got, want = set(got), set(want)
    if got != want:
        raise BadDistribution(f"{what}: missing {sorted(want - got)}, extra {sorted(got - want)}")


def parse_answer(prompt: Prompt, answer: dict, decimals: int | None = None) -> dict[str, float]:
    """Map one System One answer to `Decision.probs` keys for this prompt.

    `decimals`: if the model rounds every probability to this many decimals (Laya: 4), the sum
    tolerance widens to the worst-case rounding error, n * 0.5 * 10**-decimals. Otherwise 1e-6.
    """
    qtype = prompt.question["type"]
    if not isinstance(answer, dict) or answer.get("type") != qtype:
        raise BadDistribution(f"expected a {qtype!r} answer, got {answer!r}")
    l2o = prompt.label_to_option
    if qtype == "noul":
        p = _number(answer.get("noul"), "noul")
        if not 0.0 <= p <= 1.0:
            raise BadDistribution(f"noul outside [0, 1]: {p}")
        return {"yes": p, "no": 1.0 - p}
    probs = answer.get("probabilities")
    if not isinstance(probs, dict):
        raise BadDistribution(f"no probabilities in {answer!r}")
    if qtype == "choice":
        _same_keys(probs, l2o, "choice labels")
        mapped = {l2o[label]: p for label, p in probs.items()}
    elif qtype == "score":
        legend = answer.get("legend")
        if not isinstance(legend, dict):
            raise BadDistribution(f"score answer without a legend: {answer!r}")
        _same_keys(probs, legend, "score level keys vs legend")
        labels = list(legend.values())
        if len(set(map(str, labels))) != len(labels):
            raise BadDistribution(f"duplicate legend labels: {labels}")
        _same_keys(labels, l2o, "score legend labels")
        mapped = {l2o[legend[k]]: p for k, p in probs.items()}
    else:
        raise BadDistribution(f"unsupported question type {qtype!r}")
    tol = PROB_TOL if decimals is None else max(PROB_TOL, len(mapped) * 0.5 * 10.0 ** -decimals)
    return normalise(mapped, tol)


class CallStats(dict):
    """Counters (calls, retries, http_429, transient_errors) safe to bump from worker threads."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()

    def inc(self, key: str) -> None:
        with self._lock:
            self[key] = self.get(key, 0) + 1


def parse_retry_after(headers: Any) -> float | None:
    """Seconds to wait from `retry-after-ms` or `Retry-After` (seconds or an HTTP date)."""
    if not headers:
        return None
    try:
        headers = {str(k).lower(): v for k, v in headers.items()}
        ms = headers.get("retry-after-ms")
        if ms is not None:
            return max(0.0, float(ms) / 1000.0)
        value = headers.get("retry-after")
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            when = parsedate_to_datetime(value)
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, AttributeError):
        return None


def with_backoff(send: Callable[[], Any], classify: Callable[[Any], tuple[bool, int | None, Any]],
                 stats: CallStats) -> Any:
    """Call `send` up to MAX_TRIES times. `classify(result_or_exception)` returns
    (transient_error, http_status, headers). Retry on a transient error (connection, timeout) or
    an HTTP 429/5xx, sleeping 1, 2, 4, ... seconds, or the server's Retry-After when it sends one.
    `stats` counts calls, retries, 429s and transient errors (rate limits are unpublished, so the
    runner logs the 429 rate)."""
    delay = BACKOFF_START
    for attempt in range(1, MAX_TRIES + 1):
        stats.inc("calls")
        try:
            out, err = send(), None
        except Exception as e:  # noqa: BLE001 - classified below, re-raised if not retryable
            out, err = None, e
        transient, status, headers = classify(err if err is not None else out)
        if status == 429:
            stats.inc("http_429")
        if transient:
            stats.inc("transient_errors")
        if not transient and status not in RETRY_STATUSES:
            if err is not None:
                raise err
            return out
        what = f"HTTP {status}" if status is not None else f"{type(err).__name__}"
        if attempt == MAX_TRIES:
            raise RuntimeError(f"{what} after {MAX_TRIES} tries") from err
        stats.inc("retries")
        wait = parse_retry_after(headers)
        time.sleep(delay if wait is None else wait)
        delay *= 2
    raise AssertionError("unreachable")


class SystemOneAdapter:
    """Base for adapters whose model answers in the `/v1/systemone` response shape.

    Subclasses set `name`, `version`, `params`, `hardware` and implement `call(request) -> raw`,
    raising VersionDrift there if the answering model is not the pinned one. `raw` is what gets
    cached; `parse` rebuilds the Decision from it, so a cache hit and a fresh call agree.
    """

    name: str
    version: str
    params: dict
    hardware: str = "cpu"
    decimals: int | None = None   # see parse_answer

    def request(self, prompt: Prompt) -> dict:
        return {"state": prompt.state, "questions": {QNAME: prompt.question}}

    def call(self, request: dict) -> dict:
        raise NotImplementedError

    def parse(self, prompt: Prompt, raw: dict) -> Decision:
        try:
            answer = raw["answers"][QNAME]
        except (KeyError, TypeError) as e:
            raise BadDistribution(f"no answer named {QNAME!r} in response") from e
        return Decision(probs=parse_answer(prompt, answer, self.decimals), refused=False, raw=raw)

    def decide(self, prompt: Prompt, draw: int) -> Decision:
        """Uncached convenience: request, call, parse. Runs go through `cached_decide`."""
        return self.parse(prompt, self.call(self.request(prompt)))

    def close(self) -> None:
        pass


def cached_decide(adapter: Adapter, prompt: Prompt, draw: int, cache: ResponseCache) -> Decision:
    """Return the Decision for (adapter.name, adapter.version, prompt_hash, draw).

    Hit: parse the cached raw response. Miss: build the request, call the model, cache the raw
    response with its request and params, then parse. VersionDrift (raised by `call`) means
    nothing is cached. BadDistribution (raised by `parse`) propagates AFTER the raw response is
    cached, so the malformed answer is kept as evidence and is never re-queried; every later
    call re-raises it from the cache. Single-writer: call this from the cache owner's thread."""
    key = (adapter.name, adapter.version, prompt.prompt_hash, draw)
    hit = cache.get(*key)
    if hit is not None:
        return adapter.parse(prompt, hit)
    req = (adapter.request(prompt, draw) if getattr(adapter, "wants_draw", False)
           else adapter.request(prompt))
    raw = adapter.call(req)
    params = {"model": adapter.name, "version": adapter.version, "draw": draw, **adapter.params}
    try:
        cache.put(*key, request=req, response=raw, params=params,
                  hardware=getattr(adapter, "hardware", None))
    except CacheConflict:
        raw = cache.get(*key)
    return adapter.parse(prompt, raw)
