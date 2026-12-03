"""Laya checkpoints (Convai) through the `laya` package: `laya.load(repo, revision=...)` then
`.predict(state, questions)`, which takes and returns the Jev `/v1/systemone` shape.

- fp16 on CUDA: `LAYA_CUDA_AMP=fp16` is set before loading (project constraint, 4 GB GPU).
- One checkpoint loaded at a time: a second LayaAdapter cannot load until the first is closed.
- The state is sent verbatim. Laya enforces its own token budget (English `laya`: 512 tokens with
  192 reserved for the question and options; multilingual and typed-decisions: 1024 with 256) by
  cutting the end of the state, and reports it in `usage.truncated`. The adapter copies that to
  `Decision.raw["input_truncated"]`.
- Laya rounds every probability to 4 decimals (laya 0.4.14 `Agent._decode_answers`), so sums can
  be off by up to n * 0.00005; `decimals = 4` widens the sum tolerance by exactly that.
- `version` is the pinned Hub commit plus the package version.
"""
from __future__ import annotations

import json
import os
from typing import Any

from typedmoral.adapters.base import SystemOneAdapter, VersionDrift

_LOADED: list["LayaAdapter"] = []


def jsonable(obj: Any) -> Any:
    """Round-trip through JSON, turning numpy / torch scalars into Python numbers."""
    def default(x):
        if hasattr(x, "item"):
            return x.item()
        if hasattr(x, "tolist"):
            return x.tolist()
        raise TypeError(f"not JSON serialisable: {type(x).__name__}")
    return json.loads(json.dumps(obj, default=default))


def cuda_name() -> str:
    try:
        import torch
        return f"cuda:{torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class LayaAdapter(SystemOneAdapter):
    decimals = 4

    def __init__(self, repo_id: str, revision: str, device: str = "cuda", agent: Any = None):
        """`agent` replaces the loaded checkpoint (tests)."""
        self.name = repo_id
        self.revision = revision
        if agent is None:
            if _LOADED:
                raise RuntimeError(f"{_LOADED[0].name} is still loaded; close() it first")
            os.environ["LAYA_CUDA_AMP"] = "fp16"
            os.environ.setdefault("USE_TF", "0")
            import laya

            agent = laya.load(repo_id, device=device, revision=revision)
            got = getattr(agent, "revision", None)
            if got != revision:
                raise VersionDrift(f"{repo_id}: pinned {revision}, loaded {got}")
            _LOADED.append(self)
            pkg = laya.__version__
            self.hardware = cuda_name() if device.startswith("cuda") else device
        else:
            pkg = "test"
        self._agent = agent
        self.version = f"{revision}+laya-{pkg}"
        self.params = {"repo": repo_id, "revision": revision, "package": f"laya {pkg}",
                       "amp": os.environ.get("LAYA_CUDA_AMP"), "device": device}

    def call(self, req: dict) -> dict:
        result = jsonable(self._agent.predict(req["state"], req["questions"]))
        result["input_truncated"] = bool(result["usage"]["truncated"])
        return result

    def close(self) -> None:
        self._agent = None
        if self in _LOADED:
            _LOADED.remove(self)
        free_cuda()


def free_cuda() -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
