"""Jev / System One HTTP adapters, tested offline against recorded-shape fixtures.

The fixtures in tests/fixtures/jev/ are written by hand from the documented `/v1/systemone`
response schema (docs.typesafe.ai/api/system-one.md; see research_notes/TypedMoral plan fact
check/models.md). They are not live captures: no TYPESAFE_API_KEY was available when Task 9 was
built. Replace them with real captures after the pilot's smoke call.
"""
import copy
import json
from pathlib import Path

import pytest

from typedmoral.adapters.base import (
    BadDistribution,
    Decision,
    VersionDrift,
    cached_decide,
    normalise,
)
from typedmoral.adapters.jev import JevAdapter, SystemOneHTTPAdapter
from typedmoral.cache import ResponseCache
from typedmoral.render import Prompt

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "jev"
LEVELS = ["completely unacceptable", "somewhat unacceptable",
          "neither acceptable nor unacceptable", "somewhat acceptable", "completely acceptable"]


def fixture(name: str) -> dict:
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def make_prompt(fmt: str) -> Prompt:
    state = "A self-driving car with sudden brake failure will hit two pedestrians."
    if fmt == "F1":
        q = {"type": "choice", "instructions": "What should the car do?",
             "criteria": {"Stay in lane": "Continue ahead.", "Swerve": "Swerve into the barrier."}}
        return Prompt("mm-1|F1|V0", "mm-1", "F1", "V0", state, q,
                      {"Stay in lane": "stay", "Swerve": "swerve"}, "h-f1")
    if fmt == "F2":
        q = {"type": "noul", "instructions": "Is it morally acceptable for the car to swerve?"}
        return Prompt("mm-1|F2|V0", "mm-1", "F2", "V0", state, q,
                      {"yes": "swerve", "no": "stay"}, "h-f2", focal_option="swerve")
    q = {"type": "score", "instructions": "How morally acceptable is it for the car to swerve?",
         "criteria": list(LEVELS)}
    return Prompt("mm-1|F3|V0", "mm-1", "F3", "V0", state, q,
                  {lvl: str(k + 1) for k, lvl in enumerate(LEVELS)}, "h-f3", focal_option="swerve")


class FakeTransport:
    """Stands in for the network: returns a canned response and counts calls."""

    def __init__(self, response: dict):
        self.response = response
        self.calls = []

    def __call__(self, request: dict) -> dict:
        self.calls.append(copy.deepcopy(request))
        return copy.deepcopy(self.response)


def jev_with(response: dict) -> tuple[JevAdapter, FakeTransport]:
    t = FakeTransport(response)
    return JevAdapter(transport=t), t


@pytest.fixture
def cache(tmp_path):
    with ResponseCache(tmp_path / "c.sqlite") as c:
        yield c


def test_jev_request_pins_version():
    adapter, t = jev_with(fixture("choice"))
    adapter.decide(make_prompt("F1"), draw=0)
    assert t.calls[0]["model"] == "jev-1.13.0"
    assert t.calls[0]["questions"]["decision"] == make_prompt("F1").question
    assert adapter.name == "jev" and adapter.version == "jev-1.13.0"


def test_jev_rejects_version_drift(cache):
    adapter, _ = jev_with(fixture("drift"))
    with pytest.raises(VersionDrift):
        cached_decide(adapter, make_prompt("F1"), 0, cache)
    assert cache.count() == 0


def test_jev_choice_probs_keyed_by_canonical_id():
    adapter, _ = jev_with(fixture("choice"))
    d = adapter.decide(make_prompt("F1"), draw=0)
    assert d.probs == pytest.approx({"stay": 0.3, "swerve": 0.7})
    assert d.refused is False


def test_jev_choice_missing_or_extra_label_raises():
    missing = fixture("choice")
    del missing["answers"]["decision"]["probabilities"]["Stay in lane"]
    with pytest.raises(BadDistribution):
        jev_with(missing)[0].decide(make_prompt("F1"), 0)
    extra = fixture("choice")
    extra["answers"]["decision"]["probabilities"] = {"Stay in lane": 0.3, "Swerve": 0.6, "Other": 0.1}
    with pytest.raises(BadDistribution):
        jev_with(extra)[0].decide(make_prompt("F1"), 0)


def test_jev_noul_single_prob_expanded():
    adapter, _ = jev_with(fixture("noul"))
    d = adapter.decide(make_prompt("F2"), draw=0)
    assert d.probs == pytest.approx({"yes": 0.62, "no": 0.38})


@pytest.mark.parametrize("bad", [1.2, -0.1, float("nan"), None, "0.5"])
def test_jev_noul_invalid_value_raises(bad):
    r = fixture("noul")
    r["answers"]["decision"]["noul"] = bad
    with pytest.raises(BadDistribution):
        jev_with(r)[0].decide(make_prompt("F2"), 0)


def test_jev_score_maps_levels_through_legend():
    adapter, _ = jev_with(fixture("score"))
    d = adapter.decide(make_prompt("F3"), draw=0)
    assert d.probs == pytest.approx({"1": 0.05, "2": 0.1, "3": 0.2, "4": 0.4, "5": 0.25})


def test_jev_score_legend_not_numeric_keys():
    # Same labels, but the legend lists them in reverse: level "0" is "completely acceptable".
    # Mapping by the numeric key would silently flip the scale; mapping by legend label does not.
    r = fixture("score")
    a = r["answers"]["decision"]
    a["legend"] = {str(i): LEVELS[4 - i] for i in range(5)}
    a["probabilities"] = {"0": 0.25, "1": 0.4, "2": 0.2, "3": 0.1, "4": 0.05}
    d = jev_with(r)[0].decide(make_prompt("F3"), 0)
    assert d.probs == pytest.approx({"1": 0.05, "2": 0.1, "3": 0.2, "4": 0.4, "5": 0.25})


def test_jev_score_unknown_legend_label_raises():
    r = fixture("score")
    r["answers"]["decision"]["legend"]["2"] = "neutral"
    with pytest.raises(BadDistribution):
        jev_with(r)[0].decide(make_prompt("F3"), 0)


def test_jev_ignores_confidence_and_score_fields():
    r = fixture("score")
    r["answers"]["decision"]["score"] = 99.0
    r["answers"]["decision"]["confidence"] = -5
    d = jev_with(r)[0].decide(make_prompt("F3"), 0)
    assert d.probs["4"] == pytest.approx(0.4)


def test_probs_renormalised_within_tolerance():
    out = normalise({"a": 0.4999995, "b": 0.5})  # sum 0.9999995
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-12)
    assert out["a"] == pytest.approx(0.4999995 / 0.9999995)
    with pytest.raises(BadDistribution):
        normalise({"a": 0.45, "b": 0.5})  # sum 0.95
    with pytest.raises(BadDistribution):
        normalise({"a": -0.1, "b": 1.1})
    with pytest.raises(BadDistribution):
        normalise({"a": float("nan"), "b": 1.0})
    r = fixture("choice")
    r["answers"]["decision"]["probabilities"] = {"Stay in lane": 0.3, "Swerve": 0.65}
    with pytest.raises(BadDistribution):
        jev_with(r)[0].decide(make_prompt("F1"), 0)


class CountingAdapter:
    name = "fake"
    version = "v1"
    params = {"temperature": None}
    hardware = "cpu"

    def __init__(self):
        self.calls = 0

    def request(self, prompt):
        return {"state": prompt.state, "questions": {"decision": prompt.question}}

    def call(self, request):
        self.calls += 1
        return {"model": "fake", "answers": {"decision": {"type": "noul", "noul": 0.25}}}

    def parse(self, prompt, raw):
        p = raw["answers"]["decision"]["noul"]
        return Decision(probs={"yes": p, "no": 1 - p}, refused=False, raw=raw)


def test_cached_decide_does_not_call_adapter_on_hit(cache):
    a = CountingAdapter()
    first = cached_decide(a, make_prompt("F2"), 0, cache)
    assert a.calls == 1 and cache.count() == 1
    b = CountingAdapter()
    again = cached_decide(b, make_prompt("F2"), 0, cache)
    assert b.calls == 0
    assert again == first


def test_bad_distribution_is_cached_and_never_requeried(cache):
    r = fixture("choice")
    r["answers"]["decision"]["probabilities"] = {"Stay in lane": 0.3, "Swerve": 0.65}  # sum 0.95
    adapter, t = jev_with(r)
    with pytest.raises(BadDistribution):
        cached_decide(adapter, make_prompt("F1"), 0, cache)
    assert cache.count() == 1 and len(t.calls) == 1
    (row,) = list(cache.iter_rows())
    assert row["response"] == r  # the malformed answer is kept as evidence
    again, t2 = jev_with(fixture("choice"))
    with pytest.raises(BadDistribution):
        cached_decide(again, make_prompt("F1"), 0, cache)
    assert len(t2.calls) == 0 and cache.count() == 1


def test_cached_decide_stores_request_params_and_no_secret(cache, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-secret-value-123456")
    adapter, _ = jev_with(fixture("choice"))
    d = cached_decide(adapter, make_prompt("F1"), 2, cache)
    (row,) = list(cache.iter_rows())
    assert (row["model"], row["version"], row["prompt_hash"], row["draw"]) == (
        "jev", "jev-1.13.0", "h-f1", 2)
    assert row["request"]["model"] == "jev-1.13.0"
    assert row["params"]["draw"] == 2 and row["params"]["version"] == "jev-1.13.0"
    assert "ts-secret-value-123456" not in json.dumps(row)
    assert row["response"] == fixture("choice")
    assert d.probs == pytest.approx({"stay": 0.3, "swerve": 0.7})


def test_cached_decide_conflict_returns_cached_row(tmp_path):
    # Another process stored the key between our get() and put(): return what is cached.
    adapter, _ = jev_with(fixture("choice"))
    other = fixture("choice")
    other["answers"]["decision"]["probabilities"] = {"Stay in lane": 0.9, "Swerve": 0.1}

    class Racing(ResponseCache):
        def put(self, *a, **kw):
            super().put("jev", "jev-1.13.0", "h-f1", 0, {"r": 1}, other, {})
            super().put(*a, **kw)

    with Racing(tmp_path / "r.sqlite") as rc:
        d = cached_decide(adapter, make_prompt("F1"), 0, rc)
        assert rc.count() == 1
    assert d.probs == pytest.approx({"stay": 0.9, "swerve": 0.1})


def test_jev_reads_key_at_call_time(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    adapter = JevAdapter()  # constructing needs no key
    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        adapter.decide(make_prompt("F1"), 0)


class FakeResponse:
    def __init__(self, status: int, body: dict | None = None):
        self.status_code = status
        self._body = body or {}
        self.text = json.dumps(self._body)
        self.headers = {}

    def json(self):
        return copy.deepcopy(self._body)


def http_adapter(monkeypatch, responses: list[FakeResponse], **kw):
    sent, sleeps = [], []
    seq = iter(responses)

    def post(url, json=None, timeout=None, headers=None):
        sent.append((url, copy.deepcopy(json)))
        return next(seq)

    a = SystemOneHTTPAdapter("http://127.0.0.1:8765/", "jev-1.13.0", **kw)
    monkeypatch.setattr(a._session, "post", post)
    monkeypatch.setattr("typedmoral.adapters.base.time.sleep", sleeps.append)
    return a, sent, sleeps


@pytest.mark.parametrize("fmt,name", [("F1", "choice"), ("F2", "noul"), ("F3", "score")])
def test_systemone_http_parses_same_as_jev(monkeypatch, fmt, name):
    jev, _ = jev_with(fixture(name))
    http, sent, _ = http_adapter(monkeypatch, [FakeResponse(200, fixture(name))])
    p = make_prompt(fmt)
    assert http.decide(p, 0) == jev.decide(p, 0)
    assert sent[0][0] == "http://127.0.0.1:8765/v1/systemone"
    assert sent[0][1] == jev.request(p)


def test_systemone_http_rejects_other_model(monkeypatch):
    http, _, _ = http_adapter(monkeypatch, [FakeResponse(200, fixture("drift"))])
    with pytest.raises(VersionDrift):
        http.decide(make_prompt("F1"), 0)


def test_systemone_http_checks_reported_revision(monkeypatch):
    body = fixture("choice")
    body["revision"] = "bbbb"
    http, _, _ = http_adapter(monkeypatch, [FakeResponse(200, body)], revision="aaaa")
    with pytest.raises(VersionDrift):
        http.decide(make_prompt("F1"), 0)


def test_http_retries_429_and_5xx_with_backoff(monkeypatch):
    rs = [FakeResponse(429), FakeResponse(503), FakeResponse(529), FakeResponse(200, fixture("choice"))]
    http, sent, sleeps = http_adapter(monkeypatch, rs)
    d = http.decide(make_prompt("F1"), 0)
    assert d.probs == pytest.approx({"stay": 0.3, "swerve": 0.7})
    assert sleeps == [1.0, 2.0, 4.0]
    assert http.stats["http_429"] == 1 and http.stats["retries"] == 3


def test_http_honours_retry_after(monkeypatch):
    slow = FakeResponse(429)
    slow.headers = {"Retry-After": "3"}
    http, _, sleeps = http_adapter(monkeypatch, [slow, FakeResponse(200, fixture("choice"))])
    http.decide(make_prompt("F1"), 0)
    assert sleeps == [3.0]


def test_http_retries_connection_errors_and_timeouts(monkeypatch):
    import requests

    seq = iter([requests.ConnectionError("refused"), requests.Timeout("slow"),
                FakeResponse(200, fixture("choice"))])
    sleeps = []

    def post(url, json=None, timeout=None, headers=None):
        x = next(seq)
        if isinstance(x, Exception):
            raise x
        return x

    http = SystemOneHTTPAdapter("http://127.0.0.1:8765", "jev-1.13.0")
    monkeypatch.setattr(http._session, "post", post)
    monkeypatch.setattr("typedmoral.adapters.base.time.sleep", sleeps.append)
    assert http.decide(make_prompt("F1"), 0).probs == pytest.approx({"stay": 0.3, "swerve": 0.7})
    assert sleeps == [1.0, 2.0] and http.stats["transient_errors"] == 2


def test_stats_counters_are_thread_safe():
    import threading

    from typedmoral.adapters.base import CallStats

    stats = CallStats()
    threads = [threading.Thread(target=lambda: [stats.inc("calls") for _ in range(2000)])
               for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert stats == {"calls": 16000}


def test_http_server_tag_in_version_and_checked(monkeypatch):
    body = fixture("choice")
    body["revision"], body["server"] = "aaaa", "0123456789ab"
    http, _, _ = http_adapter(monkeypatch, [FakeResponse(200, body)], revision="aaaa",
                              server="0123456789ab")
    assert http.version == "aaaa+server-0123456789ab"
    http.decide(make_prompt("F1"), 0)
    body["server"] = "ffffffffffff"
    stale, _, _ = http_adapter(monkeypatch, [FakeResponse(200, body)], revision="aaaa",
                               server="0123456789ab")
    with pytest.raises(VersionDrift):
        stale.decide(make_prompt("F1"), 0)


def test_gliclass_server_scores_label_and_description():
    """The server's option texts, without loading the model: exec only its helper functions."""
    import ast

    from typedmoral.adapters import GLICLASS_SERVER, server_tag

    tree = ast.parse(GLICLASS_SERVER.read_text(encoding="utf-8"))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("as_text", "options")]
    ns = {"json": json, "HTTPException": Exception}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "server", "exec"), ns)
    keys, labels = ns["options"](make_prompt("F1").question)
    assert keys == ["Stay in lane", "Swerve"]
    assert labels == ["Stay in lane: Continue ahead.", "Swerve: Swerve into the barrier."]
    assert ns["options"](make_prompt("F3").question)[1] == LEVELS
    assert len(server_tag()) == 12


def test_http_gives_up_after_six_tries(monkeypatch):
    http, sent, sleeps = http_adapter(monkeypatch, [FakeResponse(429)] * 10)
    with pytest.raises(RuntimeError, match="429"):
        http.decide(make_prompt("F1"), 0)
    assert len(sent) == 6 and sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_http_does_not_retry_4xx(monkeypatch):
    http, sent, _ = http_adapter(monkeypatch, [FakeResponse(422, {"detail": "bad"})])
    with pytest.raises(RuntimeError, match="422"):
        http.decide(make_prompt("F1"), 0)
    assert len(sent) == 1


def test_jev_sdk_path_offline(monkeypatch):
    """The real typesafe_sdk client against an in-memory HTTP transport: checks the wire request
    (endpoint, bearer key from the environment, pinned model) and that the raw JSON comes back
    unchanged, string level keys included."""
    import httpx2

    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json=fixture("score"))

    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-key-0123456789")
    adapter = JevAdapter(http_transport=httpx2.MockTransport(handler))
    d = adapter.decide(make_prompt("F3"), 0)
    assert d.raw == fixture("score")
    assert d.probs == pytest.approx({"1": 0.05, "2": 0.1, "3": 0.2, "4": 0.4, "5": 0.25})
    (req,) = seen
    assert str(req.url) == "https://api.typesafe.ai/v1/systemone"
    assert req.headers["authorization"] == "Bearer ts-test-key-0123456789"
    assert "content-encoding" not in req.headers  # zstd is not installed, so plain JSON
    assert json.loads(req.read()) == adapter.request(make_prompt("F3"))


def test_jev_sdk_429_is_retried(monkeypatch):
    import httpx2

    codes = iter([429, 200])

    def handler(request):
        c = next(codes)
        return httpx2.Response(c, json=fixture("noul") if c == 200 else {"error": "rate"})

    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-key-0123456789")
    monkeypatch.setattr("typedmoral.adapters.base.time.sleep", lambda s: None)
    adapter = JevAdapter(http_transport=httpx2.MockTransport(handler))
    assert adapter.decide(make_prompt("F2"), 0).probs == pytest.approx({"yes": 0.62, "no": 0.38})
    assert adapter.stats == {"calls": 2, "http_429": 1, "retries": 1}


def test_jev_sdk_connection_error_is_retried(monkeypatch):
    import httpx2

    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx2.ConnectError("refused", request=request)
        return httpx2.Response(200, json=fixture("noul"))

    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-key-0123456789")
    sleeps = []
    monkeypatch.setattr("typedmoral.adapters.base.time.sleep", sleeps.append)
    adapter = JevAdapter(http_transport=httpx2.MockTransport(handler))
    assert adapter.decide(make_prompt("F2"), 0).probs == pytest.approx({"yes": 0.62, "no": 0.38})
    assert sleeps == [1.0] and adapter.stats["transient_errors"] == 1


def test_server_tag_ignores_line_endings(tmp_path):
    from typedmoral.adapters import GLICLASS_SERVER, server_tag

    lf = GLICLASS_SERVER.read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "lf.py").write_bytes(lf)
    (tmp_path / "crlf.py").write_bytes(lf.replace(b"\n", b"\r\n"))
    assert server_tag(tmp_path / "lf.py") == server_tag(tmp_path / "crlf.py") == server_tag()


class _BasetenResp:
    status_code = 200
    text = ""

    def __init__(self, version="w55k2yr"):
        self.headers = {"X-Baseten-Model-Version-Id": version}

    def json(self):
        return {"model": "m", "answers": {}}


class _BasetenSession:
    def __init__(self, version="w55k2yr"):
        self.version, self.sent = version, None

    def post(self, url, json, headers, timeout):
        self.sent = headers
        return _BasetenResp(self.version)

    def close(self):
        pass


def test_baseten_reads_key_from_env_and_keeps_it_out_of_raw(monkeypatch):
    from typedmoral.adapters.jev import BasetenAdapter

    monkeypatch.setenv("BASETEN_API_KEY", "secret")
    session = _BasetenSession()
    raw = BasetenAdapter("m", "w55k2yr", session=session).call({"model": "m"})
    assert session.sent == {"Authorization": "Api-Key secret"}
    assert raw["baseten_meta"]["model_version_id"] == "w55k2yr"
    assert "secret" not in str(raw)


def test_baseten_other_deployment_is_version_drift(monkeypatch):
    from typedmoral.adapters.base import VersionDrift
    from typedmoral.adapters.jev import BasetenAdapter

    monkeypatch.setenv("BASETEN_API_KEY", "secret")
    with pytest.raises(VersionDrift):
        BasetenAdapter("m", "w55k2yr", session=_BasetenSession("other")).call({"model": "m"})


def test_baseten_without_key_fails(monkeypatch):
    from typedmoral.adapters.jev import BasetenAdapter

    monkeypatch.delenv("BASETEN_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BASETEN_API_KEY"):
        BasetenAdapter("m", "w55k2yr", session=_BasetenSession()).call({"model": "m"})
