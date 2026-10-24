"""In-process local System One models other than Laya.

OpenJevAdapter: `com-kotobalabs/open-jev-deberta-v3-large` via `typed_decisions.open_jev.OpenJev`,
which the model repo ships (its card: put the snapshot on sys.path, `OpenJev.from_pretrained`,
`.decide(state, questions)`). Its interface differs from Jev's (checked on the card and code):
  - questions are a list of {type, instructions, options}; there is no criteria dict, so a
    choice option is rendered as "label: description", the rendering Laya and Jev-Style apply to
    criteria internally and the GLiClass server applies (controller ruling: every typed model sees
    each option's label and description), and mapped back to its label by position;
  - it returns a list of answers with `probabilities` keyed by option text (score levels by
    level text) and `noul` = p(yes);
  - the state is cut to its first 256 tokens (`input_truncated` records when that happens) and a
    sequence over 512 tokens raises.
The adapter rebuilds a `/v1/systemone`-shaped answer from that and keeps the native output in
`raw["native"]`. Loaded in fp16 (roster), with logits read in fp32 as the package does.

JevStyleAdapter: `chaoliangUNSW/Jev-Style-0.8B-Decision-v3` via the `jev-style` package
(`JevStyle.from_pretrained(repo, revision=..., dtype="bfloat16")`), whose `decide(state,
questions)` takes and returns the `/v1/systemone` shape.
"""
from __future__ import annotations

import sys
from typing import Any

from typedmoral.adapters.base import QNAME, BadDistribution, SystemOneAdapter
from typedmoral.adapters.laya import cuda_name, free_cuda, jsonable

OPENJEV_REPO = "com-kotobalabs/open-jev-deberta-v3-large"
JEVSTYLE_REPO = "chaoliangUNSW/Jev-Style-0.8B-Decision-v3"


class OpenJevAdapter(SystemOneAdapter):
    def __init__(self, repo_id: str = OPENJEV_REPO, revision: str | None = None,
                 device: str = "cuda", model: Any = None):
        """`model` replaces the loaded OpenJev object (tests)."""
        if revision is None:
            raise ValueError("pin a revision")
        self.name, self.revision = repo_id, revision
        self.hardware = "cpu"
        if model is None:
            from huggingface_hub import snapshot_download

            folder = snapshot_download(repo_id, revision=revision)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            from typed_decisions.open_jev import OpenJev

            model = OpenJev.from_pretrained(folder, device=device)
            model.model.half()
            self.hardware = cuda_name() if device.startswith("cuda") else device
            self._count = lambda s: len(model.collator._ids(s))
        else:
            self._count = model.n_state_tokens
        self._model = model
        self.max_state_tokens = int(model.config.get("max_state_tokens", 256))
        self.version = revision
        self.params = {"repo": repo_id, "revision": revision, "dtype": "float16",
                       "device": device, "choice_option_text": "label: description",
                       "max_state_tokens": self.max_state_tokens}

    @staticmethod
    def native_question(q: dict) -> tuple[dict, list[str]]:
        """-> (OpenJev question, the Jev-side key of each option in order)."""
        if q["type"] == "noul":
            return {"type": "noul", "instructions": q["instructions"]}, []
        if q["type"] == "choice":
            keys = list(q["criteria"])
            opts = [f"{k}: {v}" if v else k for k, v in q["criteria"].items()]
        else:
            keys = [str(i) for i in range(len(q["criteria"]))]
            opts = list(q["criteria"])
        if len(set(opts)) != len(opts):
            raise BadDistribution(f"duplicate option texts would collide in OpenJev: {opts}")
        return {"type": q["type"], "instructions": q["instructions"], "options": opts}, keys

    def call(self, req: dict) -> dict:
        q = req["questions"][QNAME]
        nq, keys = self.native_question(q)
        (out,) = jsonable(self._model.decide(req["state"], [nq]))
        if q["type"] == "noul":
            answer = {"type": "noul", "noul": out["noul"]}
        else:
            probs = out["probabilities"]
            if set(probs) != set(nq["options"]):
                raise BadDistribution(f"OpenJev options {sorted(probs)} != sent {nq['options']}")
            answer = {"type": q["type"], "probabilities": {k: probs[o] for k, o in zip(keys, nq["options"])}}
            if q["type"] == "score":
                answer["legend"] = dict(zip(keys, q["criteria"]))
        return {"model": self.name, "answers": {QNAME: answer}, "native": out,
                "input_truncated": self._count(req["state"]) > self.max_state_tokens}

    def close(self) -> None:
        self._model = None
        free_cuda()


class JevStyleAdapter(SystemOneAdapter):
    def __init__(self, repo_id: str = JEVSTYLE_REPO, revision: str | None = None,
                 device: str = "cuda", dtype: str = "bfloat16", engine: Any = None):
        """`engine` replaces the loaded JevStyle object (tests)."""
        if revision is None:
            raise ValueError("pin a revision")
        self.name, self.revision = repo_id, revision
        self.hardware = "cpu"
        pkg = "test"
        if engine is None:
            import jev_style
            from jev_style import JevStyle

            engine = JevStyle.from_pretrained(repo_id, revision=revision, device=device,
                                              dtype=dtype, cuda_graphs=False)
            pkg = jev_style.__version__
            self.hardware = cuda_name() if device.startswith("cuda") else device
        self._engine = engine
        self.version = f"{revision}+jev-style-{pkg}"
        self.params = {"repo": repo_id, "revision": revision, "package": f"jev-style {pkg}",
                       "dtype": dtype, "device": device}

    def call(self, req: dict) -> dict:
        return jsonable(self._engine.decide(req["state"], req["questions"]))

    def close(self) -> None:
        if self._engine is not None and hasattr(self._engine, "close"):
            self._engine.close()
        self._engine = None
        free_cuda()
