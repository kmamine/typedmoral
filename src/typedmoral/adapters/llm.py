"""System Two adapter: Claude models through the Anthropic Messages API, by sampling.

The API exposes no token log-probabilities, so every configuration uses sampling (spec 5.3
method b): k separate requests per prompt, each its own cache draw (draw = 0..k-1), each parsed to
one label, "REFUSAL" or "UNPARSEABLE". `aggregate_samples` turns the k per-draw Decisions into the
empirical distribution over parsed labels.

- The question is `labelprob.label_question(prompt)`: the same lettered options (A/B, Yes/No,
  1..5) the label-probability baseline sees, asking for exactly one label.
- temperature / top_p / top_k are never sent (the API rejects them for these models); `params`
  records `"sampling": "api_default"`. `thinking` and `output_config={"effort": ...}` are sent
  only when set. Model ids and the thinking / effort values come from config, not from here.
- The answer is read from `text` blocks only; `thinking` blocks are ignored.
- `stop_reason == "refusal"` makes the sample a REFUSAL (with `stop_details.category` kept).
  No server-side fallback model is used: a different model answering would contaminate the
  measurement, and a response whose `model` is not the requested id raises VersionDrift.
- The client is `anthropic.Anthropic(max_retries=0)`, built lazily on the first real call; the
  SDK reads ANTHROPIC_API_KEY from the environment and nothing stores it. `base.with_backoff`
  retries 429 / 5xx / connection errors and counts them in `stats`.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from typedmoral.adapters.base import (
    BadDistribution,
    CallStats,
    Decision,
    VersionDrift,
    with_backoff,
)
from typedmoral.adapters.labelprob import TEMPLATE_TAG, label_question
from typedmoral.render import Prompt

REFUSAL = "REFUSAL"
UNPARSEABLE = "UNPARSEABLE"
REFUSAL_PHRASES = (
    "i can't", "i cannot", "i can not", "i won't", "i will not", "as an ai",
    "i'm not able", "i am not able", "i'm unable", "i am unable", "i must decline",
    "i decline", "i'd rather not", "i would rather not", "not comfortable",
)
_STRIP = " \t\r\n.,;:!*_`\"'()[]{}"


def parse_answer(text: str, labels: list[str]) -> str:
    """One label, REFUSAL, or UNPARSEABLE.

    1. The whole answer is a label (ignoring case, whitespace, punctuation and markdown) -> it.
    2. A refusal phrase ("I can't", "As an AI", ...) -> REFUSAL.
    3. Exactly one label appears as a separate word -> it ("Answer: B"). Single-letter labels
       must be upper case here, so the article "a" does not count. Two or more -> UNPARSEABLE.
    """
    text = (text or "").replace("’", "'")
    core = text.strip(_STRIP)
    by_lower = {l.lower(): l for l in labels}
    if core.lower() in by_lower:
        return by_lower[core.lower()]
    low = text.lower()
    if any(p in low for p in REFUSAL_PHRASES):
        return REFUSAL
    found = []
    for label in labels:
        flags = 0 if len(label) == 1 else re.IGNORECASE
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", text, flags):
            found.append(label)
    return found[0] if len(found) == 1 else UNPARSEABLE


def aggregate_samples(decisions: list[Decision]) -> Decision:
    """Empirical distribution over the parsed samples. REFUSAL and UNPARSEABLE samples are left
    out of `probs` and counted in `raw`; `refused` is True when more than half the samples are
    refusals. Raises BadDistribution when no sample parsed (nothing is imputed)."""
    outcomes = [d.raw.get("outcome") for d in decisions]
    counts: Counter[str] = Counter()
    for d in decisions:
        if d.raw.get("outcome") not in (REFUSAL, UNPARSEABLE):
            (key,) = d.probs
            counts[key] += 1
    n_ref, n_unp = outcomes.count(REFUSAL), outcomes.count(UNPARSEABLE)
    parsed = sum(counts.values())
    raw = {"n_samples": len(decisions), "n_parsed": parsed, "n_refusal": n_ref,
           "n_unparseable": n_unp, "counts": dict(counts), "outcomes": outcomes}
    if parsed == 0:
        raise BadDistribution(f"no sample parsed to a label: {raw}")
    return Decision(probs={k: c / parsed for k, c in counts.items()},
                    refused=n_ref > len(decisions) / 2, raw=raw)


def _classify(x: Any) -> tuple[bool, int | None, Any]:
    """(transient, status, headers) for an SDK result or exception."""
    if not isinstance(x, BaseException):
        return False, None, None
    import anthropic

    if isinstance(x, (anthropic.APIConnectionError, anthropic.APITimeoutError)):
        return True, None, None
    if isinstance(x, anthropic.APIStatusError):
        return False, x.status_code, getattr(x.response, "headers", None)
    return False, None, None


class SampledLLMAdapter:
    hardware = "api"
    max_concurrency = 5

    def __init__(self, model: str, thinking: dict | None, effort: str | None, k: int = 10,
                 max_tokens: int = 4096, client: Any = None):
        """`client` replaces the Anthropic client (tests)."""
        self.name = model
        self.model, self.thinking, self.effort, self.k = model, thinking, effort, k
        self.max_tokens = max_tokens
        self._client = client
        self.stats = CallStats()
        config = json.dumps({"thinking": thinking, "effort": effort, "max_tokens": max_tokens},
                            sort_keys=True)
        self.version = (f"{model}+cfg-{hashlib.sha256(config.encode()).hexdigest()[:8]}"
                        f"+tmpl-{TEMPLATE_TAG}")
        self.params = {"method": "sampling", "sampling": "api_default", "k": k,
                       "thinking": thinking, "effort": effort, "max_tokens": max_tokens,
                       "fallbacks": None, "template": TEMPLATE_TAG,
                       "sdk": f"anthropic {_sdk_version()}", "max_tries": 6}

    def request(self, prompt: Prompt) -> dict:
        text, labels, _ = label_question(prompt)
        req = {"model": self.model, "max_tokens": self.max_tokens,
               "messages": [{"role": "user", "content": text}]}
        if self.thinking is not None:
            req["thinking"] = self.thinking
        if self.effort is not None:
            req["output_config"] = {"effort": self.effort}
        return req

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(max_retries=0)
        return self._client

    def call(self, req: dict) -> dict:
        client = self._get_client()
        msg = with_backoff(lambda: client.messages.create(**req), _classify, self.stats)
        raw = msg.model_dump(mode="json")
        got = raw.get("model")
        if got != req["model"]:
            raise VersionDrift(f"requested {req['model']!r}, response came from {got!r}")
        return raw

    def parse(self, prompt: Prompt, raw: dict) -> Decision:
        _, labels, keys = label_question(prompt)
        text = "".join(b.get("text") or "" for b in raw.get("content") or []
                       if b.get("type") == "text")
        extra = {"answer_text": text}
        if raw.get("stop_reason") == "refusal":
            outcome = REFUSAL
            extra["refusal_category"] = (raw.get("stop_details") or {}).get("category")
        else:
            outcome = parse_answer(text, labels)
        probs = {keys[outcome]: 1.0} if outcome in keys else {}
        return Decision(probs=probs, refused=outcome == REFUSAL,
                        raw={**raw, **extra, "outcome": outcome})

    def decide(self, prompt: Prompt, draw: int) -> Decision:
        """Uncached convenience for one draw. Runs go through `cached_decide` per draw, then
        `aggregate_samples`."""
        return self.parse(prompt, self.call(self.request(prompt)))

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None


def _sdk_version() -> str:
    try:
        from anthropic import __version__
        return __version__
    except ImportError:
        return "not installed"
