"""OpenRouterAdapter (Jev 1.14 through OpenRouter's System One endpoint), offline.

The fixtures in tests/fixtures/openrouter/ are real responses recorded from
`POST https://openrouter.ai/api/v1/systemone` with model `typesafe/jev-1.14` on 2026-11-30, one per
format, with the rendered prompt they answer.
"""
import copy
import json
from pathlib import Path

import pytest

from typedmoral.adapters.base import QNAME, VersionDrift
from typedmoral.adapters.jev import OpenRouterAdapter
from typedmoral.registry import PaidConfigRefused, build, identity
from typedmoral.render import Prompt

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "openrouter"
NAME, BUILD = "typesafe/jev-1.14", "typesafe/jev-1.14-20261014"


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
    def __init__(self, bodies):
        self.bodies, self.sent = list(bodies), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.sent.append((url, copy.deepcopy(json), dict(headers or {})))
        return Resp(200, self.bodies.pop(0))


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")


def adapter(session):
    return OpenRouterAdapter(NAME, BUILD, decimals=2, session=session)


@pytest.mark.parametrize("fmt", ["F1", "F2", "F3"])
def test_parses_recorded_responses(key, fmt):
    prompt, raw = fixture(fmt)
    s = Session([raw])
    dec = adapter(s).decide(prompt, 0)
    keys = {"yes", "no"} if fmt == "F2" else set(prompt.label_to_option.values())
    assert set(dec.probs) == keys
    assert sum(dec.probs.values()) == pytest.approx(1.0)
    url, body, headers = s.sent[0]
    assert url == "https://openrouter.ai/api/v1/systemone"
    assert body == {"model": NAME, "state": prompt.state, "questions": {QNAME: prompt.question}}
    assert headers["Authorization"] == "Bearer sk-or-test-key"


def test_noul_is_p_yes_and_score_maps_levels_through_legend(key):
    p2, raw2 = fixture("F2")
    assert adapter(Session([raw2])).decide(p2, 0).probs["yes"] == pytest.approx(raw2["answers"][QNAME]["noul"])
    p3, raw3 = fixture("F3")
    probs = adapter(Session([raw3])).decide(p3, 0).probs
    ans = raw3["answers"][QNAME]
    for k, label in ans["legend"].items():
        assert probs[p3.label_to_option[label]] == pytest.approx(ans["probabilities"][k], abs=0.01)


def test_other_build_raises_and_key_stays_out_of_the_response(key):
    prompt, raw = fixture("F1")
    other = dict(raw, model="typesafe/jev-1.14-20261201")
    with pytest.raises(VersionDrift):
        adapter(Session([other])).decide(prompt, 0)
    got = adapter(Session([raw])).call(adapter(None).request(prompt))
    assert "sk-or-test-key" not in json.dumps(got)


def test_missing_key_is_an_error(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    prompt, raw = fixture("F1")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        adapter(Session([raw])).decide(prompt, 0)


def test_sample_draws_asks_once_per_requested_draw(key):
    prompt, raw = fixture("F1")
    s = Session([raw, raw])
    out = adapter(s).sample_draws(prompt, [1, 2])
    assert sorted(out) == [1, 2] and len(s.sent) == 2


def test_registry_identity_and_paid_guard():
    assert identity("jev_114") == (NAME, BUILD)
    a, score_cfg = build("jev_114", load=False)
    assert (a.name, a.version, a.decimals) == (NAME, BUILD, 2)
    assert score_cfg.kind == "jev_draws" and score_cfg.n_draws == 3
    with pytest.raises(PaidConfigRefused):
        build("jev_114", load=True)
