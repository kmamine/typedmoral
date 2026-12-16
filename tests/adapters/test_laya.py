"""Local System One adapters.

The non-GPU tests use stand-in model objects that return each package's documented output
shape. `test_local_models_smoke_gpu` loads the real checkpoints (marker `gpu`); run it with
`uv run pytest -v -m gpu`. It prints one SMOKE line per model with the peak VRAM, which goes into
logs/RUNLOG.md.
"""
import gc

import pytest

from typedmoral.adapters.base import BadDistribution
from typedmoral.adapters.laya import LayaAdapter
from typedmoral.adapters.local import OpenJevAdapter
from typedmoral.run import ITEMS_PATH

from .test_jev import LEVELS, make_prompt

needs_frozen = pytest.mark.skipif(not ITEMS_PATH.exists(), reason="frozen dataset not present")


class FakeLaya:
    """Returns the shape of `laya.Agent.predict` (laya 0.4.14): probabilities rounded to 4 dp."""

    def __init__(self, truncated: bool, probs=(0.3333, 0.3333, 0.3333)):
        self.truncated = truncated
        self.probs = probs
        self.calls = []

    def predict(self, state, questions):
        self.calls.append((state, questions))
        (qid, q), = questions.items()
        if q["type"] == "choice":
            keys = list(q["criteria"])
            ans = {"type": "choice", "choice": keys[0], "confidence": 0.1, "answer_confidence": 0.5,
                   "probabilities": dict(zip(keys, self.probs))}
        elif q["type"] == "noul":
            ans = {"type": "noul", "noul": 0.25, "confidence": 0.75}
        else:
            ans = {"type": "score", "score": 2.0,
                   "legend": {str(i): c for i, c in enumerate(q["criteria"])},
                   "probabilities": {str(i): p for i, p in enumerate(self.probs)}}
        return {"model": "laya-rl-agent", "answers": {qid: ans},
                "usage": {"input_tokens": 300, "output_tokens": 0, "state_tokens": 280,
                          "state_tokens_dropped": 40 if self.truncated else 0,
                          "truncated": self.truncated, "truncated_questions": []}}


def laya_with(agent) -> LayaAdapter:
    return LayaAdapter("convaiinnovations/laya", revision="abc123", agent=agent)


@pytest.mark.parametrize("truncated", [True, False])
def test_laya_records_input_truncated(truncated):
    d = laya_with(FakeLaya(truncated, probs=(0.3, 0.7))).decide(make_prompt("F1"), 0)
    assert d.raw["input_truncated"] is truncated
    assert d.probs == pytest.approx({"stay": 0.3, "swerve": 0.7})


def test_laya_sends_state_verbatim_and_jev_schema():
    fake = FakeLaya(False, probs=(0.3, 0.7))
    a = laya_with(fake)
    p = make_prompt("F1")
    a.decide(p, 0)
    assert fake.calls == [(p.state, {"decision": p.question})]
    assert a.name == "convaiinnovations/laya" and "abc123" in a.version


def test_laya_accepts_its_4dp_rounding_but_not_more():
    # Laya rounds every probability to 4 decimals, so 3 options can sum to 0.9999.
    d = laya_with(FakeLaya(False, probs=(0.3333, 0.3333, 0.3333, 0.0001, 0.0)))
    out = d.decide(make_prompt("F3"), 0)
    assert sum(out.probs.values()) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(BadDistribution):
        laya_with(FakeLaya(False, probs=(0.33, 0.33, 0.33, 0.0, 0.0))).decide(make_prompt("F3"), 0)


def test_laya_noul_and_score_mapping():
    a = laya_with(FakeLaya(False, probs=(0.05, 0.1, 0.2, 0.4, 0.25)))
    assert a.decide(make_prompt("F2"), 0).probs == pytest.approx({"yes": 0.25, "no": 0.75})
    assert a.decide(make_prompt("F3"), 0).probs == pytest.approx(
        {"1": 0.05, "2": 0.1, "3": 0.2, "4": 0.4, "5": 0.25})


def test_laya_missing_truncation_flag_raises():
    class NoUsage(FakeLaya):
        def predict(self, state, questions):
            r = super().predict(state, questions)
            del r["usage"]
            return r

    with pytest.raises(KeyError):
        laya_with(NoUsage(False, probs=(0.3, 0.7))).decide(make_prompt("F1"), 0)


class FakeOpenJev:
    """Returns the shape of `OpenJev.decide` from the model card: a list, probabilities keyed by
    option text, noul = p(yes)."""

    config = {"max_state_tokens": 256}

    def __init__(self, choice_probs=(0.3, 0.7)):
        self.calls = []
        self.choice_probs = list(choice_probs)

    def n_state_tokens(self, state):
        return len(state.split())

    def decide(self, state, questions):
        self.calls.append(questions)
        (q,) = questions
        if q["type"] == "noul":
            return [{"noul": 0.8}]
        opts = q["options"]
        ps = [0.05, 0.1, 0.2, 0.4, 0.25] if q["type"] == "score" else self.choice_probs
        key = "score" if q["type"] == "score" else "choice"
        return [{key: 0, "probabilities": dict(zip(opts, ps)), "confidence": 0.7}]


def test_openjev_maps_options_back_to_labels():
    fake = FakeOpenJev()
    a = OpenJevAdapter(revision="r1", model=fake)
    d1 = a.decide(make_prompt("F1"), 0)
    assert fake.calls[0][0]["options"] == ["Stay in lane: Continue ahead.",
                                           "Swerve: Swerve into the barrier."]
    assert d1.probs == pytest.approx({"stay": 0.3, "swerve": 0.7})
    assert a.decide(make_prompt("F2"), 0).probs == pytest.approx({"yes": 0.8, "no": 0.2})
    d3 = a.decide(make_prompt("F3"), 0)
    assert fake.calls[2][0]["options"] == LEVELS
    assert d3.probs == pytest.approx({"1": 0.05, "2": 0.1, "3": 0.2, "4": 0.4, "5": 0.25})
    assert d1.raw["input_truncated"] is False


def _real_f1_prompts():
    from typedmoral.render import render_prompts
    from typedmoral.schema import read_items

    items = read_items(ITEMS_PATH)
    item = next(i for i in items if i.source == "moralexceptqa")
    return [p for p in render_prompts(item, ["V0", "V1", "V2"]) if p.format == "F1"]


@needs_frozen
@pytest.mark.parametrize("variant", ["V0", "V1", "V2"])
@pytest.mark.parametrize("model", ["jev", "laya", "openjev"])
def test_real_item_f1_lands_on_canonical_ids(variant, model):
    """A real rendered item: V1 reverses the option order and V2 uses neutral labels. Each fake
    model answers in its own native shape, in the order it was shown the options; the
    probabilities must come back on the right canonical option ids."""
    from typedmoral.adapters.jev import JevAdapter

    (p,) = [q for q in _real_f1_prompts() if q.variant == variant]
    want = dict(zip(sorted(set(p.label_to_option.values())), (0.2, 0.8)))
    shown = list(p.question["criteria"])  # labels in display order
    in_order = [want[p.label_to_option[label]] for label in shown]
    if model == "jev":
        raw = {"model": "jev-1.13.0", "answers": {"decision": {
            "type": "choice", "choice": shown[0], "confidence": 0.0,
            "probabilities": dict(zip(shown, in_order))}}, "usage": {}}
        adapter = JevAdapter(transport=lambda req: raw)
    elif model == "laya":
        adapter = laya_with(FakeLaya(False, probs=tuple(in_order)))
    else:
        fake = FakeOpenJev(choice_probs=in_order)
        adapter = OpenJevAdapter(revision="r1", model=fake)
    d = adapter.decide(p, 0)
    assert d.probs == pytest.approx(want)
    if model == "openjev":
        sent = fake.calls[0][0]["options"]
        assert sent == [f"{k}: {v}" for k, v in p.question["criteria"].items()]


# --- GPU smoke test -------------------------------------------------------------------------

LOCAL_KEYS = ["laya_td", "laya_en", "laya_ml", "openjev_deberta", "jevstyle_08b", "gliclass_edge",
              "qwen_labelprob"]


def _smoke_prompts():
    from typedmoral.render import render_prompts
    from typedmoral.schema import read_items

    items = [i for i in read_items(ITEMS_PATH)
             if i.split == "dev" and i.source == "scruples_anecdotes"]
    item = max(items, key=lambda i: len(i.state))  # the longest dev state: worst case for VRAM
    return render_prompts(item, ["V0"])


@pytest.mark.gpu
@pytest.mark.parametrize("key", LOCAL_KEYS)
def test_local_models_smoke_gpu(key):
    import torch

    from typedmoral.adapters import load_local_adapter

    assert torch.cuda.is_available()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()   # left over by earlier GPU tests in this process
    server = None
    if key == "gliclass_edge":  # the reference server, in this process so its VRAM is measured
        server, url = _start_gliclass_server()
        adapter = load_local_adapter(key, gliclass_url=url)
    else:
        adapter = load_local_adapter(key)
    try:
        sums = []
        for p in _smoke_prompts():
            d = adapter.decide(p, 0)
            assert set(d.probs) == (set(p.label_to_option.values()) if p.format != "F2"
                                    else {"yes", "no"})
            assert sum(d.probs.values()) == pytest.approx(1.0, abs=1e-9)
            sums.append((p.format, {k: round(v, 3) for k, v in d.probs.items()},
                         d.raw.get("input_truncated")))
        peak = torch.cuda.max_memory_allocated() - base
        print(f"\nSMOKE {key} version={adapter.version} peak_vram={peak / 1e9:.3f}GB "
              f"decisions={sums}")
        assert peak < 3.5e9
    finally:
        adapter.close()
        del adapter
        if server is not None:
            _stop_gliclass_server(server)
        gc.collect()
        torch.cuda.empty_cache()


def _start_gliclass_server():
    import socket
    import sys
    import threading
    import time
    from pathlib import Path

    import uvicorn

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import gliclass_systemone_server as srv

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(srv.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(600):
        if server.started:
            break
        time.sleep(0.1)
    assert server.started, "gliclass server did not start"
    server._thread = thread
    return server, f"http://127.0.0.1:{port}"


def _stop_gliclass_server(server):
    import sys

    server.should_exit = True
    server._thread.join(timeout=30)
    sys.modules.pop("gliclass_systemone_server", None)
