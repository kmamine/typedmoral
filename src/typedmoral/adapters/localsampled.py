"""System Two adapter: a local open model (Qwen/Qwen3-0.6B) sampled with k separate answers.

Same protocol as llm.SampledLLMAdapter, whose `parse` is reused unchanged: the raw response is
shaped like an Anthropic message (`content` text blocks, `stop_reason`), so per-draw parsing
(`parse_answer`) and `aggregate_samples` are the shared ones. Nothing is imputed.

- Prompt: `labelprob.label_question(prompt)` as one user turn through the chat template, with
  `enable_thinking` False or True per config.
- Sampling (Qwen's recommended settings): thinking on T=0.6 top_p=0.95 top_k=20, max_new_tokens
  2048; thinking off T=0.7 top_p=0.8 top_k=20, max_new_tokens 64.
- One `generate` call per prompt makes k samples (num_return_sequences), seeded from SEED and
  the prompt hash, so a re-run reproduces them. Sample j is cache draw j: `cached_decide` passes
  the draw in the request (`wants_draw`), the batch is generated once and held in memory while
  the draws of that prompt are served, and regenerated identically if only some draws are cached.
- The `<think>...</think>` block is removed before parsing; the raw response keeps its length
  (`thinking_chars`), not its text. An unclosed think block (cut at max_new_tokens) leaves an
  empty answer, which parses as UNPARSEABLE.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from typedmoral.adapters.base import CallStats
from typedmoral.adapters.labelprob import TEMPLATE_TAG, label_question
from typedmoral.adapters.llm import SampledLLMAdapter
from typedmoral.config import SEED
from typedmoral.render import Prompt

QWEN06_REPO = "Qwen/Qwen3-0.6B"
QWEN06_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"   # cached Hub main commit

SAMPLING = {
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 2048},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 64},
}
# Sequences per generate call. Thinking-on KV cache (10 x ~2.5k tokens) does not fit the 4 GB GPU
# next to the model, so it runs 2 calls of 5; call c is seeded seed + c.
CHUNK = {True: 5, False: 10}


def split_think(text: str) -> tuple[str, str, bool]:
    """-> (answer, thinking, unclosed). Text before the first </think> is thinking (an unclosed
    block is all thinking, answer empty)."""
    if "</think>" in text:
        thinking, answer = text.split("</think>", 1)
        return answer.strip(), thinking.replace("<think>", "").strip(), False
    if "<think>" in text:
        return "", text.replace("<think>", "").strip(), True
    return text.strip(), "", False


def prompt_seed(prompt_hash: str, seed: int = SEED) -> int:
    return int(hashlib.sha256(f"{seed}:{prompt_hash}".encode()).hexdigest()[:8], 16)


def identity(name: str, revision: str, thinking: bool, k: int = 10) -> tuple[str, str]:
    s = SAMPLING[thinking]
    cfg = json.dumps({"thinking": thinking, "k": k, "seed": SEED, **s,
                      **({"chunk": CHUNK[thinking]} if CHUNK[thinking] < k else {})}, sort_keys=True)
    return name, (f"{revision}+bf16+think-{'on' if thinking else 'off'}"
                  f"+cfg-{hashlib.sha256(cfg.encode()).hexdigest()[:8]}+tmpl-{TEMPLATE_TAG}")


class LocalSampledAdapter(SampledLLMAdapter):
    max_concurrency = 1
    wants_draw = True

    def __init__(self, model_id: str = QWEN06_REPO, revision: str = QWEN06_REVISION,
                 thinking: bool = False, k: int = 10, device: str = "cuda",
                 model: Any = None, tokenizer: Any = None):
        """`model` and `tokenizer` replace the loaded checkpoint (tests)."""
        self.thinking, self.k, self.revision = bool(thinking), k, revision
        self.sampling = dict(SAMPLING[self.thinking])
        self.hardware = "cpu"
        if model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from typedmoral.adapters.laya import cuda_name

            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, torch_dtype=torch.bfloat16,
                device_map={"": 0} if device.startswith("cuda") else device)
            model.eval()
            self.hardware = cuda_name() if device.startswith("cuda") else device
        self._model, self._tokenizer = model, tokenizer
        self._batch: tuple[str, list[dict]] | None = None
        self.stats = CallStats()
        self.name, self.version = identity(model_id, revision, self.thinking, k)
        self.params = {"repo": model_id, "revision": revision, "dtype": "bfloat16",
                       "method": "sampling", "k": k, "enable_thinking": self.thinking,
                       "seed": SEED, "seed_rule": "sha256(SEED:prompt_hash)[:8] + chunk index",
                       "chunk": CHUNK[self.thinking],
                       "template": TEMPLATE_TAG, "device": device, **self.sampling}

    def request(self, prompt: Prompt, draw: int = 0) -> dict:
        text, _, _ = label_question(prompt)
        return {"messages": [{"role": "user", "content": text}], "draw": draw,
                "seed": prompt_seed(prompt.prompt_hash), "k": self.k,
                "enable_thinking": self.thinking, "chunk": CHUNK[self.thinking],
                **self.sampling}

    def _generate(self, req: dict) -> list[dict]:
        import torch

        tok, model = self._tokenizer, self._model
        chat = tok.apply_chat_template(req["messages"], tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=req["enable_thinking"])
        enc = tok(chat, return_tensors="pt", add_special_tokens=False)
        device = getattr(model, "device", "cpu")
        n_in = int(enc["input_ids"].shape[1])
        rows = []
        for c, n in enumerate(range(0, req["k"], req["chunk"])):
            torch.manual_seed(req["seed"] + c)
            with torch.no_grad():
                out = model.generate(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device), do_sample=True,
                    temperature=req["temperature"], top_p=req["top_p"], top_k=req["top_k"],
                    max_new_tokens=req["max_new_tokens"],
                    num_return_sequences=min(req["chunk"], req["k"] - n),
                    pad_token_id=tok.pad_token_id)
            rows += list(out[:, n_in:])
        samples = []
        for row in rows:
            n_out = int((row != tok.pad_token_id).sum())
            text = tok.decode(row, skip_special_tokens=True)
            answer, thinking, unclosed = split_think(text)
            samples.append({
                "model": self.name, "revision": self.revision,
                "content": [{"type": "text", "text": answer}],
                "stop_reason": "max_tokens" if n_out >= req["max_new_tokens"] else "end_turn",
                "thinking_chars": len(thinking), "think_unclosed": unclosed,
                "usage": {"input_tokens": n_in, "output_tokens": n_out}})
        return samples

    def call(self, req: dict) -> dict:
        key = json.dumps({k: v for k, v in req.items() if k != "draw"}, sort_keys=True)
        if self._batch is None or self._batch[0] != key:
            self._batch = (key, self._generate(req))
        return self._batch[1][req["draw"]]

    def decide(self, prompt: Prompt, draw: int) -> Any:
        return self.parse(prompt, self.call(self.request(prompt, draw)))

    def close(self) -> None:
        from typedmoral.adapters.laya import free_cuda

        self._model, self._batch = None, None
        free_cuda()
