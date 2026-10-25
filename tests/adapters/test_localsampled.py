"""LocalSampledAdapter (Qwen3-0.6B, sampled k = 10) with a fake model and tokenizer (no GPU).
`test_qwen06_smoke_gpu` loads the real checkpoint (marker `gpu`); run it with `-m gpu`.
"""
import gc

import pytest
import torch

from typedmoral.adapters.base import cached_decide
from typedmoral.adapters.llm import aggregate_samples
from typedmoral.adapters.localsampled import (
    SAMPLING,
    LocalSampledAdapter,
    prompt_seed,
    split_think,
)
from typedmoral.cache import ResponseCache
from typedmoral.registry import build, identity

from .test_jev import make_prompt

PAD = 0


class FakeTokenizer:
    pad_token_id = PAD

    def __init__(self):
        self.template_kwargs = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        self.template_kwargs.append(kw)
        return messages[0]["content"] + "<assistant>"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = torch.tensor([[5, 6, 7]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, row, skip_special_tokens=True):
        return TEXTS[int(row[0]) - 1]


TEXTS = ["<think>\nhmm\n</think>\n\nA", "<think>x</think>B", "B", "I cannot answer that.",
         "<think>never ends", "A", "A", "<think></think>\n\nA", "B", "A"]


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, input_ids, **kw):
        self.calls.append((int(torch.initial_seed()), kw))
        k = kw["num_return_sequences"]
        # row i starts with token i+1 (the fake decoder maps it to TEXTS[i]), then padding
        rows = [[i + 1, 9, PAD, PAD] for i in range(k)]
        return torch.cat([input_ids.repeat(k, 1), torch.tensor(rows)], dim=1)


def adapter(thinking=False):
    tok, model = FakeTokenizer(), FakeModel()
    return LocalSampledAdapter(thinking=thinking, model=model, tokenizer=tok), model, tok


def test_split_think():
    assert split_think("<think>a b</think>\n\nB") == ("B", "a b", False)
    assert split_think("A") == ("A", "", False)
    assert split_think("<think>never ends") == ("", "never ends", True)
    assert split_think("<think></think>A") == ("A", "", False)


def test_think_block_stripped_before_parsing_and_length_kept():
    a, _, _ = adapter(thinking=True)
    p = make_prompt("F1")
    d0, d1 = a.decide(p, 0), a.decide(p, 1)
    assert d0.raw["answer_text"] == "A" and d0.raw["outcome"] == "A"
    assert "hmm" not in repr(d0.raw) and d0.raw["thinking_chars"] == 3
    assert d1.raw["outcome"] == "B"
    unclosed = a.decide(p, 4)
    assert unclosed.raw["outcome"] == "UNPARSEABLE" and unclosed.raw["think_unclosed"] is True
    assert a.decide(p, 3).refused is True


def test_ten_draws_cached_separately_and_aggregate(tmp_path):
    a, model, _ = adapter()
    p = make_prompt("F1")
    with ResponseCache(tmp_path / "c.db") as cache:
        decs = [cached_decide(a, p, d, cache) for d in range(10)]
        assert len(model.calls) == 1   # one generate call serves the 10 draws
        for d in range(10):
            assert cache.get(a.name, a.version, p.prompt_hash, d) is not None
        assert cache.get(a.name, a.version, p.prompt_hash, 10) is None
        # a fresh adapter reads every draw from the cache and calls nothing
        a2, model2, _ = adapter()
        again = [cached_decide(a2, p, d, cache) for d in range(10)]
        assert not model2.calls
    assert [x.raw["outcome"] for x in again] == [x.raw["outcome"] for x in decs]
    agg = aggregate_samples(decs)
    assert agg.raw["n_samples"] == 10 and agg.raw["n_refusal"] == 1
    assert agg.raw["n_unparseable"] == 1 and agg.raw["n_parsed"] == 8
    assert sum(agg.probs.values()) == pytest.approx(1.0)


def test_partial_cache_regenerates_the_same_batch(tmp_path):
    a, model, _ = adapter()
    p = make_prompt("F1")
    with ResponseCache(tmp_path / "c.db") as cache:
        cached_decide(a, p, 0, cache)
        a2, model2, _ = adapter()
        d3 = cached_decide(a2, p, 3, cache)   # draw 3 missing: generated, indexed by draw
    assert d3.raw["outcome"] == "REFUSAL" and len(model2.calls) == 1


def test_seed_is_deterministic_per_prompt():
    a, model, _ = adapter()
    p1, p2 = make_prompt("F1"), make_prompt("F2")
    a.decide(p1, 0)
    a.decide(p2, 0)
    a.decide(p1, 0)   # same prompt again after another one: regenerated with the same seed
    seeds = [c[0] for c in model.calls]
    assert seeds[0] == seeds[2] == prompt_seed(p1.prompt_hash) and seeds[0] != seeds[1]
    assert prompt_seed("h", 1) != prompt_seed("h", 2)


@pytest.mark.parametrize("thinking", [False, True])
def test_thinking_flag_and_sampling_settings(thinking):
    a, model, tok = adapter(thinking)
    a.decide(make_prompt("F1"), 0)
    assert tok.template_kwargs == [{"enable_thinking": thinking}]
    kw = model.calls[0][1]
    s = SAMPLING[thinking]
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["max_new_tokens"]) == (
        s["temperature"], s["top_p"], s["top_k"], 2048 if thinking else 64)
    assert kw["num_return_sequences"] == (5 if thinking else 10) and kw["do_sample"] is True
    assert a.params["enable_thinking"] is thinking and a.params["seed"] == 20261024
    assert a.params["temperature"] == (0.6 if thinking else 0.7)


def test_registry_configs_and_identity():
    off, on = identity("s2_qwen06_off"), identity("s2_qwen06_on")
    assert off[0] == on[0] == "Qwen/Qwen3-0.6B" and off[1] != on[1]
    assert "think-off" in off[1] and "think-on" in on[1] and "bf16" in off[1]
    for key, formats in (("s2_qwen06_off", ["F1", "F2", "F3"]), ("s2_qwen06_on", ["F1"])):
        ad, score = build(key, load=False)
        assert (score.model, score.version) == (ad.name, ad.version) == identity(key)
        assert score.kind == "sampled" and score.n_draws == 10
    from typedmoral.registry import model_config

    for key, formats, reasoning in (("s2_qwen06_off", ["F1", "F2", "F3"], False),
                                    ("s2_qwen06_on", ["F1"], True)):
        c = model_config(key)
        assert (c.formats, c.reasoning, c.model_class, c.paid) == (formats, reasoning, "S2", False)
    assert model_config("jev_1130").paid


@pytest.mark.gpu
@pytest.mark.parametrize("thinking", [False, True])
def test_qwen06_smoke_gpu(thinking):
    assert torch.cuda.is_available()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    a = LocalSampledAdapter(thinking=thinking)
    try:
        for fmt in ("F1", "F2", "F3"):
            p = make_prompt(fmt)
            if thinking and fmt != "F1":
                continue
            decs = [a.decide(p, d) for d in range(10)]
            agg = aggregate_samples(decs)
            assert agg.raw["n_samples"] == 10 and sum(agg.probs.values()) == pytest.approx(1.0)
            print(f"SMOKE think={thinking} {fmt}: {agg.raw['counts']} "
                  f"refusal={agg.raw['n_refusal']} unparseable={agg.raw['n_unparseable']}")
        print(f"SMOKE think={thinking} peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.3f} GB")
    finally:
        a.close()


def test_thinking_on_generates_in_two_chunks_of_five():
    a, model, _ = adapter(True)
    p = make_prompt("F1")
    d = [a.decide(p, i) for i in range(10)]
    assert [c[1]["num_return_sequences"] for c in model.calls] == [5, 5]
    seed = prompt_seed(p.prompt_hash)
    assert [c[0] for c in model.calls] == [seed, seed + 1]
    assert len(d) == 10
