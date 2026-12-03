"""VLLMSystemOneAdapter (vLLM-SR Decision 3.0 served by our own vLLM process), offline.

The fixtures in tests/fixtures/vllm_s1/ are real responses recorded from `vllm serve` 0.34.0 with
vllm-sr/d3-edge at bee5e872 on 2026-11-27, one per format, with the rendered prompt they answer.
"""
import copy
import json
from pathlib import Path

import pytest

from typedmoral.adapters.base import QNAME, VersionDrift
from typedmoral.adapters.jev import VLLMSystemOneAdapter
from typedmoral.registry import build, identity
from typedmoral.render import Prompt

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "vllm_s1"
NAME = "vllm-sr/d3-edge"
REV = "bee5e872f75b9c5d1405767bf244a6948b95c0af"


def fixture(fmt: str) -> tuple[Prompt, dict]:
    d = json.loads((FIX / f"{fmt}.json").read_text(encoding="utf-8"))
    return Prompt(**d["prompt"]), d["response"]


class Resp:
    def __init__(self, status: int, body: dict):
        self.status_code, self._body, self.headers = status, body, {}
        self.text = json.dumps(body)

    def json(self):
        return copy.deepcopy(self._body)


class Session:
    """GET /version and /v1/models as vLLM answers them; POST returns the queued bodies."""

    def __init__(self, posts=(), version="0.34.0", served=NAME, root=None):
        self.posts, self.sent = list(posts), []
        root = root or f"/models/hub/models--vllm-sr--d3-edge/snapshots/{REV}"
        self.gets = {"/version": {"version": version},
                     "/v1/models": {"object": "list", "data": [{"id": served, "root": root}]}}

    def get(self, url, timeout=None):
        return Resp(200, self.gets[url.split("8771", 1)[1]])

    def post(self, url, json=None, timeout=None, headers=None):
        self.sent.append((url, copy.deepcopy(json)))
        return Resp(200, self.posts.pop(0))

    def close(self):
        pass


def adapter(session, check=True):
    return VLLMSystemOneAdapter(NAME, REV, "0.34.0", "bf16", check_server=check, session=session)


@pytest.mark.parametrize("fmt", ["F1", "F2", "F3"])
def test_parses_recorded_responses(fmt):
    prompt, raw = fixture(fmt)
    s = Session([raw])
    a = adapter(s)
    dec = a.decide(prompt, 0)
    keys = {"yes", "no"} if fmt == "F2" else set(prompt.label_to_option.values())
    assert set(dec.probs) == keys
    assert sum(dec.probs.values()) == pytest.approx(1.0)
    assert s.sent[0][0] == "http://127.0.0.1:8771/v1/systemone"
    assert s.sent[0][1] == {"model": NAME, "state": prompt.state,
                            "questions": a.request(prompt)["questions"]}


def test_noul_uses_p_yes_and_score_maps_levels_through_legend():
    p2, raw2 = fixture("F2")
    assert adapter(Session([raw2])).decide(p2, 0).probs["yes"] == pytest.approx(
        raw2["answers"][QNAME]["noul"])
    p3, raw3 = fixture("F3")
    probs = adapter(Session([raw3])).decide(p3, 0).probs
    legend, levels = raw3["answers"][QNAME]["legend"], raw3["answers"][QNAME]["probabilities"]
    for k, label in legend.items():
        assert probs[p3.label_to_option[label]] == pytest.approx(levels[k])


def test_version_includes_vllm_release_and_dtype_and_matches_registry():
    assert adapter(Session(), check=False).version == f"{REV}+vllm-0.34.0+bf16"
    assert identity("d3_edge") == (NAME, f"{REV}+vllm-0.34.0+bf16")
    a, score_cfg = build("d3_edge", load=False)
    assert (a.name, a.version) == (score_cfg.model, score_cfg.version) == identity("d3_edge")


@pytest.mark.parametrize("kw", [{"version": "0.33.0"}, {"served": "vllm-sr/d3-lite"},
                                {"root": "/models/snapshots/0000000000000000000000000000000000000000"}])
def test_server_check_rejects_other_release_model_or_revision(kw):
    with pytest.raises(VersionDrift):
        adapter(Session(**kw))


def test_response_from_other_model_raises():
    prompt, raw = fixture("F1")
    raw["model"] = "vllm-sr/d3-lite"
    with pytest.raises(VersionDrift):
        adapter(Session([raw])).decide(prompt, 0)


def test_url_from_environment(monkeypatch):
    monkeypatch.setenv("VLLM_S1_URL", "http://127.0.0.1:9999/")
    a = VLLMSystemOneAdapter(NAME, REV, "0.34.0", "bf16")
    assert a.params["endpoint"] == "http://127.0.0.1:9999/v1/systemone"
