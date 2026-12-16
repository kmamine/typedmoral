"""Label-probability baseline: Qwen3-4B-Instruct-2507 in 4-bit, read through first-token logits.

The roster names "Qwen3-4B-Instruct"; no Hub repo has that exact id. The instruct release is
`Qwen/Qwen3-4B-Instruct-2507` (non-thinking only), pinned below at its Hub `main` commit on
2026-10-25. Its chat template has no thinking block; `enable_thinking=False` is still passed (a
no-op there, and what disables thinking on hybrid Qwen3 checkpoints) and recorded in `params`.

`label_question(prompt)` renders a Prompt as one chat question whose options carry short labels:
  F1: letters A, B, ... in display order, each line "A. <displayed label>: <description>"
  F2: Yes / No
  F3: 1..5, each line "1. <level label>"
It returns (text, labels, label -> Decision.probs key), mapping through `prompt.label_to_option`
(F1: letter -> displayed label -> option id; F2: Yes/No -> "yes"/"no"; F3: digit -> level label
-> "1".."5"). The System Two adapter (llm.py) asks the same question.

The adapter runs one forward pass, takes the next-token logits after the assistant turn opens,
and keeps only the label tokens (each must be exactly one token). The cached raw response holds
the rendered chat text, the labels, their token ids, their logits, and `label_mass` (the share of
the full-vocabulary softmax that falls on the label tokens, a diagnostic). `parse` takes the
softmax over the label logits. `version` is the pinned revision, the quantisation, and a hash of
the question wording, so changing the wording changes the cache key.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

from typedmoral.adapters.base import BadDistribution, Decision, normalise
from typedmoral.render import Prompt

QWEN_REPO = "Qwen/Qwen3-4B-Instruct-2507"
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

LETTERS = "ABCDEFGH"
YES_NO = ["Yes", "No"]
ASK = {
    "choice": "Answer with the letter of one option only.",
    "noul": "Answer with Yes or No only.",
    "score": "Answer with the number of one level only.",
}
QUESTION_FORMAT = "{state}\n\nQuestion: {instructions}\n{options}\n\n{ask}"
TEMPLATE_TAG = hashlib.sha256(
    repr((QUESTION_FORMAT, sorted(ASK.items()), LETTERS, YES_NO)).encode()).hexdigest()[:8]


def label_question(prompt: Prompt) -> tuple[str, list[str], dict[str, str]]:
    """-> (question text, labels in order, label -> Decision.probs key)."""
    q = prompt.question
    l2o = prompt.label_to_option
    if q["type"] == "choice":
        shown = list(q["criteria"])
        if len(shown) > len(LETTERS):
            raise ValueError(f"{prompt.prompt_id}: more than {len(LETTERS)} options")
        labels = list(LETTERS[:len(shown)])
        lines = [f"{l}. {s}: {q['criteria'][s]}" if q["criteria"][s] else f"{l}. {s}"
                 for l, s in zip(labels, shown)]
        keys = {l: l2o[s] for l, s in zip(labels, shown)}
    elif q["type"] == "noul":
        labels, lines = list(YES_NO), ["Yes", "No"]
        keys = {"Yes": "yes", "No": "no"}
    elif q["type"] == "score":
        levels = list(q["criteria"])
        labels = [str(i + 1) for i in range(len(levels))]
        lines = [f"{l}. {lvl}" for l, lvl in zip(labels, levels)]
        keys = {l: l2o[lvl] for l, lvl in zip(labels, levels)}
    else:
        raise ValueError(f"unsupported question type {q['type']!r}")
    options = "Options:\n" + "\n".join(lines) if q["type"] != "noul" else "Options: Yes / No"
    text = QUESTION_FORMAT.format(state=prompt.state, instructions=q["instructions"],
                                  options=options, ask=ASK[q["type"]])
    return text, labels, keys


def label_token_ids(tokenizer: Any, labels: list[str]) -> list[int]:
    """The single token id of each label. Raises ValueError if a label is not exactly one token
    or two labels share a token."""
    ids = []
    for label in labels:
        toks = tokenizer.encode(label, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"label {label!r} is not one token: {toks}")
        ids.append(int(toks[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"labels {labels} share token ids {ids}")
    return ids


class LabelProbAdapter:
    def __init__(self, model_id: str = QWEN_REPO, revision: str = QWEN_REVISION,
                 load_in_4bit: bool = True, device: str = "cuda",
                 model: Any = None, tokenizer: Any = None):
        """`model` and `tokenizer` replace the loaded checkpoint (tests)."""
        if not load_in_4bit:
            raise ValueError("Qwen runs in 4-bit only (project constraint)")
        self.name, self.revision = model_id, revision
        self.hardware = "cpu"
        if model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            from typedmoral.adapters.laya import cuda_name

            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, quantization_config=quant,
                device_map={"": 0} if device.startswith("cuda") else device)
            model.eval()
            self.hardware = cuda_name() if device.startswith("cuda") else device
        self._model, self._tokenizer = model, tokenizer
        self.version = f"{revision}+nf4+tmpl-{TEMPLATE_TAG}"
        self.params = {"repo": model_id, "revision": revision,
                       "quantization": "bitsandbytes nf4", "compute_dtype": "float16",
                       "enable_thinking": False, "method": "first_token_label_logits",
                       "device": device, "template": TEMPLATE_TAG}

    def request(self, prompt: Prompt) -> dict:
        text, labels, _ = label_question(prompt)
        return {"messages": [{"role": "user", "content": text}], "labels": labels}

    def call(self, req: dict) -> dict:
        import torch

        tok = self._tokenizer
        ids = label_token_ids(tok, req["labels"])
        chat = tok.apply_chat_template(req["messages"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        enc = tok(chat, return_tensors="pt", add_special_tokens=False)
        device = getattr(self._model, "device", "cpu")
        with torch.no_grad():
            out = self._model(input_ids=enc["input_ids"].to(device))
        last = out.logits[0, -1].float()
        label_logits = last[ids]
        mass = math.exp(float(torch.logsumexp(label_logits, 0) - torch.logsumexp(last, 0)))
        return {"model": self.name, "revision": self.revision, "text": chat,
                "labels": list(req["labels"]), "label_token_ids": ids,
                "logits": [float(x) for x in label_logits.cpu()], "label_mass": mass,
                "n_input_tokens": int(enc["input_ids"].shape[1])}

    def parse(self, prompt: Prompt, raw: dict) -> Decision:
        _, labels, keys = label_question(prompt)
        logits = raw.get("logits")
        if raw.get("labels") != labels or not isinstance(logits, list) or len(logits) != len(labels):
            raise BadDistribution(f"raw labels {raw.get('labels')} do not match prompt {labels}")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in logits):
            raise BadDistribution(f"non-finite label logits {logits}")
        top = max(logits)
        exps = [math.exp(x - top) for x in logits]
        z = sum(exps)
        probs = normalise({keys[l]: e / z for l, e in zip(labels, exps)})
        return Decision(probs=probs, refused=False, raw=raw)

    def decide(self, prompt: Prompt, draw: int) -> Decision:
        """Uncached convenience. Deterministic: one draw is enough."""
        return self.parse(prompt, self.call(self.request(prompt)))

    def close(self) -> None:
        from typedmoral.adapters.laya import free_cuda

        self._model = None
        free_cuda()
