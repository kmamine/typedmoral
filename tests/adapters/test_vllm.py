"""VLLMSampledAdapter (an open model behind vLLM's OpenAI-compatible API, sampled k = 10) with a
fake HTTP session: no server is contacted."""
import json

import pytest

from typedmoral.adapters.base import VersionDrift, cached_decide
from typedmoral.adapters.llm import UNPARSEABLE, aggregate_samples
from typedmoral.adapters.localsampled import prompt_seed
from typedmoral.adapters.vllm import SAMPLING, VLLMSampledAdapter
from typedmoral.cache import ResponseCache
from typedmoral.registry import build, identity, model_config

from .test_jev import make_prompt

MODEL = "Qwen/Qwen3.6-35B-A3B"
VERSION = "vllm-0.24.0"


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.headers = status, body, {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeSession:
    """Answers every chat request with `contents` (and `reasoning`, `finish`) per choice."""

    def __init__(self, contents, reasoning=None, finish=None, model=MODEL, server="0.24.0"):
        self.contents, self.reasoning, self.finish = contents, reasoning, finish
        self.model, self.server = model, server
        self.posts, self.gets = [], []

    def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append((url, json, headers))
        choices = [{"index": i, "finish_reason": (self.finish or ["stop"] * json["n"])[i],
                    "message": {"role": "assistant", "content": self.contents[i],
                                "reasoning": (self.reasoning or [None] * json["n"])[i]}}
                   for i in range(json["n"])]
        return FakeResponse(200, {"id": "chatcmpl-1", "model": self.model, "choices": choices,
                                  "usage": {"prompt_tokens": 30, "completion_tokens": 40}})

    def get(self, url, headers=None, timeout=None):
        self.gets.append(url)
        if url.endswith("/version"):
            return FakeResponse(200, {"version": self.server})
        return FakeResponse(200, {"data": [{"id": self.model}]})

    def close(self):
        pass


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("VLLM_ENDPOINT", "http://vllm.test:8000/v1")
    monkeypatch.setenv("VLLM_API_KEY", "not-a-real-key-123")


def test_one_request_serves_all_ten_draws_with_the_prompt_seed(tmp_path, env):
    session = FakeSession(["A"] * 7 + ["B"] * 3)
    a = VLLMSampledAdapter(MODEL, VERSION, thinking=False, k=10, session=session)
    p = make_prompt("F1")
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        decs = [cached_decide(a, p, d, cache) for d in range(10)]
        assert cache.count() == 10
    assert len(session.posts) == 1
    url, body, headers = session.posts[0]
    assert url == "http://vllm.test:8000/v1/chat/completions"
    assert headers == {"Authorization": "Bearer not-a-real-key-123"}
    assert body["n"] == 10 and body["seed"] == prompt_seed(p.prompt_hash) and "draw" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert {k: body[k] for k in SAMPLING[False]} == SAMPLING[False]
    assert aggregate_samples(decs).probs == pytest.approx({"stay": 0.7, "swerve": 0.3})


def test_thinking_trace_is_kept_apart_from_the_answer(env):
    session = FakeSession(["\n\nB", None], reasoning=["weighing both options", "still thinking"],
                          finish=["stop", "length"])
    a = VLLMSampledAdapter(MODEL, VERSION, thinking=True, k=2, session=session)
    p = make_prompt("F1")
    raws = [a.call(a.request(p, d)) for d in range(2)]
    assert raws[0]["reasoning"] == "weighing both options" and raws[0]["stop_reason"] == "end_turn"
    assert a.parse(p, raws[0]).probs == {"swerve": 1.0}
    assert raws[1]["stop_reason"] == "max_tokens"
    assert a.parse(p, raws[1]).raw["outcome"] == UNPARSEABLE   # cut inside the thinking
    assert session.posts[0][1]["chat_template_kwargs"] == {"enable_thinking": True}


def test_another_model_answering_is_version_drift(env):
    a = VLLMSampledAdapter(MODEL, VERSION, session=FakeSession(["A"] * 10, model="other/model"))
    with pytest.raises(VersionDrift):
        a.call(a.request(make_prompt("F1"), 0))


def test_server_check_refuses_another_vllm_version_or_a_missing_model(env):
    with pytest.raises(VersionDrift):
        VLLMSampledAdapter(MODEL, VERSION, session=FakeSession([], server="0.25.0"), check_server=True)
    with pytest.raises(VersionDrift):
        VLLMSampledAdapter(MODEL, VERSION, session=FakeSession([], model="other/model"),
                           check_server=True)
    VLLMSampledAdapter(MODEL, VERSION, session=FakeSession([]), check_server=True)


def test_key_stays_out_of_the_cache(tmp_path, env):
    a = VLLMSampledAdapter(MODEL, VERSION, session=FakeSession(["A"] * 10))
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        cached_decide(a, make_prompt("F2"), 0, cache)
        rows = json.dumps(list(cache.iter_rows()))
    assert "not-a-real-key-123" not in rows


def test_cache_refuses_the_vllm_key(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "abcdefgh12345678")
    with ResponseCache(tmp_path / "c.sqlite") as cache, pytest.raises(ValueError):
        cache.put("m", "v", "h", 0, request={}, response={"leak": "abcdefgh12345678"}, params={})


def test_missing_environment_fails_before_any_call(monkeypatch):
    monkeypatch.delenv("VLLM_ENDPOINT", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    session = FakeSession(["A"] * 10)
    a = VLLMSampledAdapter(MODEL, VERSION, session=session)
    with pytest.raises(RuntimeError, match="VLLM_ENDPOINT"):
        a.call(a.request(make_prompt("F1"), 0))
    assert session.posts == []


def test_registry_builds_both_reasoning_modes_parse_only():
    for key, thinking in (("s2_qwen36_off", False), ("s2_qwen36_on", True)):
        cfg = model_config(key)
        assert (cfg.model_class, cfg.family, cfg.reasoning) == ("S2", "s2_qwen36", thinking)
        adapter, score_cfg = build(key, load=False)
        assert (adapter.name, adapter.version) == identity(key)
        assert (score_cfg.model, score_cfg.version) == identity(key)
        assert score_cfg.kind == "sampled" and score_cfg.n_draws == 10
    assert model_config("s2_qwen36_on").formats == ["F1"]
    assert identity("s2_qwen36_on")[1] != identity("s2_qwen36_off")[1]
