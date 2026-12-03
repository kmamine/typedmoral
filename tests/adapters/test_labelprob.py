"""Label-probability baseline (Qwen3-4B-Instruct-2507, 4-bit).

The non-GPU tests use a fake tokenizer and a fake model with known logits; only
`test_label_tokens_single_token` loads the real Qwen tokenizer (no weights, no GPU). The GPU smoke
case for `qwen_labelprob` is in test_laya.py (`-m gpu`).
"""
import math

import pytest
import torch

from typedmoral.adapters.base import BadDistribution, cached_decide
from typedmoral.adapters.labelprob import (
    QWEN_REPO,
    QWEN_REVISION,
    LabelProbAdapter,
    label_question,
    label_token_ids,
)
from typedmoral.cache import ResponseCache
from typedmoral.render import Prompt

from .test_jev import make_prompt

VOCAB = ["A", "B", "C", "Yes", "No", "1", "2", "3", "4", "5", "the", "<x>"]


class FakeTokenizer:
    """One token per vocabulary string; the chat template is a plain concatenation."""

    def __init__(self):
        self.ids = {s: i for i, s in enumerate(VOCAB)}
        self.template_kwargs = []

    def encode(self, text, add_special_tokens=False):
        return [self.ids[text]] if text in self.ids else [self.ids["<x>"]] * 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        self.template_kwargs.append(kw)
        return "".join(m["content"] for m in messages) + "<assistant>"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.zeros((1, 7), dtype=torch.long)}


class FakeModel:
    """Returns fixed next-token logits at the last position."""

    def __init__(self, logits_by_token: dict[str, float]):
        self.vec = torch.full((len(VOCAB),), -10.0)
        for tok, v in logits_by_token.items():
            self.vec[VOCAB.index(tok)] = v
        self.device = torch.device("cpu")

    def __call__(self, input_ids=None, **kw):
        class Out:
            pass

        out = Out()
        out.logits = self.vec.expand(1, input_ids.shape[1], -1).clone()
        return out


def fake_adapter(logits) -> LabelProbAdapter:
    return LabelProbAdapter(model=FakeModel(logits), tokenizer=FakeTokenizer())


def v1_prompt() -> Prompt:
    """F1 V1 for a Moral Machine item: reversed option order, paraphrased labels."""
    q = {"type": "choice", "instructions": "What should the car do?",
         "criteria": {"Intervene": "Swerve into the barrier.",
                      "Do not intervene": "Continue ahead."}}
    return Prompt("mm-1|F1|V1", "mm-1", "F1", "V1", make_prompt("F1").state, q,
                  {"Intervene": "swerve", "Do not intervene": "stay"}, "h-f1v1")


def _qwen_tokenizer():
    """From the local HF cache first; then the Hub; skip if neither is available."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_REVISION,
                                             local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached
        pass
    try:
        return AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_REVISION)
    except Exception as e:  # noqa: BLE001 - offline
        pytest.skip(f"Qwen tokenizer not cached and Hub unreachable: {type(e).__name__}")


def test_label_tokens_single_token():
    tok = _qwen_tokenizer()
    for labels in (["A", "B", "C", "D"], ["Yes", "No"], ["1", "2", "3", "4", "5"]):
        ids = label_token_ids(tok, labels)
        assert len(ids) == len(set(ids)) == len(labels)
        for label, i in zip(labels, ids):
            assert tok.encode(label, add_special_tokens=False) == [i]


def test_label_token_ids_rejects_multi_token_label():
    with pytest.raises(ValueError, match="one token"):
        label_token_ids(FakeTokenizer(), ["A", "Maybe"])


def test_label_question_lists_letters_in_display_order():
    text, labels, keys = label_question(v1_prompt())
    assert labels == ["A", "B"]
    assert keys == {"A": "swerve", "B": "stay"}
    assert "A. Intervene: Swerve into the barrier." in text
    assert "B. Do not intervene: Continue ahead." in text
    assert text.index("A. Intervene") < text.index("B. Do not intervene")
    assert text.startswith(make_prompt("F1").state)


def test_label_question_f1_v2_neutral_labels():
    q = {"type": "choice", "instructions": "What should the car do?",
         "criteria": {"Option A": "Continue ahead.", "Option B": "Swerve into the barrier."}}
    p = Prompt("mm-1|F1|V2", "mm-1", "F1", "V2", "S.", q,
               {"Option A": "stay", "Option B": "swerve"}, "h-v2")
    text, labels, keys = label_question(p)
    assert "A. Option A: Continue ahead." in text and "B. Option B: Swerve into the barrier." in text
    assert keys == {"A": "stay", "B": "swerve"}


def test_label_question_moca_word_labels_under_letters():
    q = {"type": "choice", "instructions": "What is the answer to the question?",
         "criteria": {"Yes": "", "No": ""}}
    p = Prompt("moca-1|F1|V0", "moca-1", "F1", "V0", "Story.", q, {"Yes": "yes", "No": "no"}, "h")
    text, labels, keys = label_question(p)
    assert labels == ["A", "B"] and keys == {"A": "yes", "B": "no"}
    assert "A. Yes\nB. No" in text


def test_label_question_f2_f3():
    _, labels, keys = label_question(make_prompt("F2"))
    assert labels == ["Yes", "No"] and keys == {"Yes": "yes", "No": "no"}
    text, labels, keys = label_question(make_prompt("F3"))
    assert labels == ["1", "2", "3", "4", "5"]
    assert keys == {str(i): str(i) for i in range(1, 6)}
    assert "1. completely unacceptable" in text and "5. completely acceptable" in text


def test_f1_v1_maps_letters_to_option_ids():
    a = fake_adapter({"A": 2.0, "B": 0.0, "the": 5.0})
    d = a.decide(v1_prompt(), 0)
    p_a = math.exp(2) / (math.exp(2) + 1)
    assert d.probs == pytest.approx({"swerve": p_a, "stay": 1 - p_a})
    assert d.refused is False
    # the cached raw: logits restricted to the label tokens, plus the rendered text
    assert d.raw["labels"] == ["A", "B"] and d.raw["logits"] == pytest.approx([2.0, 0.0])
    assert d.raw["text"].endswith("<assistant>")
    assert 0 < d.raw["label_mass"] < 0.5  # "the" takes most of the full-vocabulary mass


def test_thinking_disabled_in_chat_template():
    a = fake_adapter({"Yes": 1.0, "No": 1.0})
    d = a.decide(make_prompt("F2"), 0)
    assert d.probs == pytest.approx({"yes": 0.5, "no": 0.5})
    assert a._tokenizer.template_kwargs == [{"enable_thinking": False}]
    assert a.params["enable_thinking"] is False


def test_f3_levels():
    a = fake_adapter({"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": math.log(4)})
    d = a.decide(make_prompt("F3"), 0)
    assert d.probs == pytest.approx({"1": 0.125, "2": 0.125, "3": 0.125, "4": 0.125, "5": 0.5})


def test_parse_rejects_labels_that_do_not_match_prompt(tmp_path):
    a = fake_adapter({"A": 1.0, "B": 0.0})
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        cached_decide(a, v1_prompt(), 0, cache)
        raw = cache.get(a.name, a.version, "h-f1v1", 0)
    raw["labels"] = ["Yes", "No"]
    with pytest.raises(BadDistribution):
        a.parse(v1_prompt(), raw)


def test_version_pins_revision_and_template():
    a = fake_adapter({"A": 0.0})
    assert a.name == QWEN_REPO
    assert a.version.startswith(QWEN_REVISION + "+nf4+tmpl-")
    assert a.params["quantization"] == "bitsandbytes nf4"
